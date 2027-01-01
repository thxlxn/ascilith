//! Reusable, data-driven 2D/3D game audio engine built on [`kira`].
//!
//! Provides a mixer bus graph (`master` with gentle dynamics headroom, shared spatial `reverb`
//! send track, and `weapons` / `foley` / `impacts` / `ambience` / `ui` sub-tracks), a 3D
//! listener synced to the active camera, zero-leak auto-cleaning spatial one-shot tracks,
//! in-memory decoded sound caching with optional leading-silence trimming and mono downmix,
//! and graceful silent no-op degradation when no OS audio device is available or an asset
//! file is missing.

use glam::{Mat3, Quat, Vec3};
use kira::effect::compressor::CompressorBuilder;
use kira::effect::reverb::{ReverbBuilder, ReverbHandle};
use kira::listener::ListenerHandle;
use kira::sound::{PlaybackPosition, PlaybackState};
use kira::sound::static_sound::{StaticSoundData, StaticSoundHandle};
use kira::track::{
    MainTrackBuilder, SendTrackBuilder, SendTrackHandle, SpatialTrackBuilder,
    SpatialTrackDistances, SpatialTrackHandle, TrackBuilder, TrackHandle,
};
use kira::{
    AudioManager, AudioManagerSettings, Capacities, Decibels, DefaultBackend, Easing, Frame, Mix,
    Panning, PlaybackRate, Tween,
};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

/// Default amplitude threshold in dBFS below which leading frames are stripped on one-shot SFX.
pub const DEFAULT_SILENCE_TRIM_THRESHOLD_DB: f32 = -55.0;

/// Minimum dB level treated as silence in mixer gain helpers.
pub const MIN_BUS_DB: f32 = -60.0;

/// Maximum dB boost allowed via [`AudioEngine::set_bus_volume_db`].
pub const MAX_BUS_DB: f32 = 12.0;

/// Mixer bus routing target for playback and live volume control.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum AudioBus {
    /// Final master output track (with gentle headroom compression).
    Master,
    /// Gunshots, launchers, and weapon transients (routes to master + dynamic reverb send).
    Weapons,
    /// Reloads, bolt racks, footsteps, gear rattle, and shell casings (master + reverb send).
    Foley,
    /// Bullet impacts, steel pings, and surface hits (master + reverb send).
    Impacts,
    /// Stereo wind, industrial drones, and world ambience loops (master only, dry).
    Ambience,
    /// Inventory clicks, drag-drop feedback, and HUD chirps (master only, bypasses reverb).
    Ui,
}

impl AudioBus {
    /// All mixer buses in display order.
    pub const ALL: [Self; 6] = [
        Self::Master,
        Self::Weapons,
        Self::Foley,
        Self::Impacts,
        Self::Ambience,
        Self::Ui,
    ];

    /// Short uppercase display label for debug/tuner UIs.
    pub fn label(self) -> &'static str {
        match self {
            Self::Master => "MASTER",
            Self::Weapons => "WEAPONS",
            Self::Foley => "FOLEY",
            Self::Impacts => "IMPACTS",
            Self::Ambience => "AMBIENCE",
            Self::Ui => "UI",
        }
    }

    fn index(self) -> usize {
        match self {
            Self::Master => 0,
            Self::Weapons => 1,
            Self::Foley => 2,
            Self::Impacts => 3,
            Self::Ambience => 4,
            Self::Ui => 5,
        }
    }
}

/// Named acoustic space presets applied to the shared spatial reverb send track.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum EnvironmentPreset {
    /// Open outdoor exterior: dry, punchy transients with a short, heavily damped tail.
    #[default]
    Outdoor,
    /// Enclosed concrete/steel bunker interior: tight, bright industrial chamber reflection.
    IndoorBunker,
}

impl EnvironmentPreset {
    /// Short uppercase display label for debug/tuner UIs.
    pub fn label(self) -> &'static str {
        match self {
            Self::Outdoor => "OUTDOOR",
            Self::IndoorBunker => "INDOOR BUNKER",
        }
    }

    /// Returns the acoustic reverb parameters for this environment preset.
    pub fn reverb_settings(self) -> ReverbSettings {
        match self {
            Self::Outdoor => ReverbSettings {
                send_volume_db: -18.5,
                feedback: 0.42,
                damping: 0.74,
                stereo_width: 0.85,
                weapons_send_db: 0.0,
                foley_send_db: -5.5,
                impacts_send_db: -2.0,
            },
            Self::IndoorBunker => ReverbSettings {
                send_volume_db: -5.5,
                feedback: 0.74,
                damping: 0.34,
                stereo_width: 0.95,
                weapons_send_db: 1.0,
                foley_send_db: -3.5,
                impacts_send_db: -1.0,
            },
        }
    }
}

/// Parameter bundle controlling the shared reverb send track and per-bus send weights.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ReverbSettings {
    /// Return level of the shared reverb send track in decibels (`-60.0..=+6.0`).
    pub send_volume_db: f32,
    /// Room decay / feedback (`0.0..=0.98`; higher = longer tail).
    pub feedback: f64,
    /// High-frequency absorption (`0.0..=1.0`; higher = darker, warmer tail).
    pub damping: f64,
    /// Stereo spread of the wet reflections (`0.0..=1.0`).
    pub stereo_width: f64,
    /// Relative send level from the `weapons` bus into the reverb track (dB).
    pub weapons_send_db: f32,
    /// Relative send level from the `foley` bus into the reverb track (dB).
    pub foley_send_db: f32,
    /// Relative send level from the `impacts` bus into the reverb track (dB).
    pub impacts_send_db: f32,
}

impl Default for ReverbSettings {
    fn default() -> Self {
        EnvironmentPreset::Outdoor.reverb_settings()
    }
}

/// Distance attenuation curve for 3D spatial tracks.
///
/// Note that Kira interpolates attenuation in decibels (`-60 dB .. 0 dB`), so `OutPow`
/// curves approximate physically smooth inverse-distance rolloff without dropping off a
/// cliff just past `min_distance`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum AttenuationCurve {
    /// Linear decibel fade between `min_distance` and `max_distance`.
    Linear,
    /// Smooth inverse-distance-like decibel rolloff across `min_distance..max_distance`.
    #[default]
    Natural,
    /// Gentle slow rolloff that keeps distant gunfire and heavy machinery audible farther out.
    FarCarrying,
    /// Constant volume regardless of listener distance (panning only).
    None,
}

impl AttenuationCurve {
    fn to_kira_easing(self) -> Option<Easing> {
        match self {
            Self::Linear => Some(Easing::Linear),
            Self::Natural => Some(Easing::OutPowf(1.6)),
            Self::FarCarrying => Some(Easing::OutPowi(2)),
            Self::None => None,
        }
    }
}

/// Spatial attenuation and panning settings for 3D sounds played via [`AudioEngine::play_3d`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SpatialParams {
    /// Distance in meters within which the emitter plays at full volume.
    pub min_distance: f32,
    /// Distance in meters at which the emitter attenuates to silence.
    pub max_distance: f32,
    /// Stereo panning strength (`0.0` = centered, `1.0` = full directional ear panning).
    pub spatialization_strength: f32,
    /// Distance volume rolloff curve.
    pub attenuation: AttenuationCurve,
}

impl Default for SpatialParams {
    fn default() -> Self {
        Self {
            min_distance: 1.5,
            max_distance: 65.0,
            spatialization_strength: 0.80,
            attenuation: AttenuationCurve::Natural,
        }
    }
}

/// Playback parameters for 2D and 3D sounds.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PlayParams {
    /// Base volume offset in decibels (`0.0` = unity).
    pub volume_db: f32,
    /// Base playback speed / pitch multiplier (`1.0` = native speed).
    pub playback_rate: f32,
    /// Symmetric random pitch spread fraction (e.g., `0.045` yields `±4.5%` rate jitter).
    pub pitch_jitter: f32,
    /// Symmetric random volume spread in decibels (e.g., `0.6` yields `±0.6 dB` gain jitter).
    pub volume_jitter_db: f32,
    /// Stereo panning for 2D playback (`-1.0` = hard left, `0.0` = center, `1.0` = hard right).
    pub panning: f32,
    /// Whether the sound loops continuously until stopped via [`SoundHandle::stop_fade`].
    pub looping: bool,
    /// Optional starting playback offset in seconds (useful to de-phase identical loops).
    pub start_position_secs: f32,
    /// Optional fade-in duration in seconds (`0.0` = immediate transient start).
    pub fade_in_secs: f32,
    /// Whether leading silence below [`DEFAULT_SILENCE_TRIM_THRESHOLD_DB`] is stripped on load.
    pub trim_leading_silence: bool,
    /// Override mono downmix behavior (`None` = mono for 3D playback, original channels for 2D).
    pub downmix_mono: Option<bool>,
    /// 3D attenuation and panning settings (ignored by [`AudioEngine::play_2d`]).
    pub spatial: SpatialParams,
}

impl Default for PlayParams {
    fn default() -> Self {
        Self {
            volume_db: 0.0,
            playback_rate: 1.0,
            pitch_jitter: 0.0,
            volume_jitter_db: 0.0,
            panning: 0.0,
            looping: false,
            start_position_secs: 0.0,
            fade_in_secs: 0.0,
            trim_leading_silence: true,
            downmix_mono: None,
            spatial: SpatialParams::default(),
        }
    }
}

impl PlayParams {
    /// Creates default playback parameters (`0 dB`, rate `1.0`, leading silence trimmed).
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the base volume in decibels.
    pub fn with_volume_db(mut self, volume_db: f32) -> Self {
        self.volume_db = volume_db;
        self
    }

    /// Sets the base playback rate / pitch multiplier.
    pub fn with_playback_rate(mut self, playback_rate: f32) -> Self {
        self.playback_rate = playback_rate;
        self
    }

    /// Sets symmetric fractional pitch jitter (e.g., `0.045` = `±4.5%`).
    pub fn with_pitch_jitter(mut self, pitch_jitter: f32) -> Self {
        self.pitch_jitter = pitch_jitter.abs();
        self
    }

    /// Sets symmetric random volume jitter in decibels.
    pub fn with_volume_jitter_db(mut self, volume_jitter_db: f32) -> Self {
        self.volume_jitter_db = volume_jitter_db.abs();
        self
    }

    /// Sets 2D stereo panning (`-1.0..=1.0`).
    pub fn with_panning(mut self, panning: f32) -> Self {
        self.panning = panning.clamp(-1.0, 1.0);
        self
    }

    /// Enables or disables seamless full-clip looping.
    pub fn with_looping(mut self, looping: bool) -> Self {
        self.looping = looping;
        self
    }

    /// Sets an optional starting playback offset in seconds (wrapped cleanly within clip duration).
    pub fn with_start_position_secs(mut self, secs: f32) -> Self {
        self.start_position_secs = if secs.is_finite() && secs > 0.0 {
            secs
        } else {
            0.0
        };
        self
    }

    /// Sets an optional fade-in duration in seconds.
    pub fn with_fade_in_secs(mut self, fade_in_secs: f32) -> Self {
        self.fade_in_secs = fade_in_secs.max(0.0);
        self
    }

    /// Controls whether leading silence below `-55 dB` is stripped from the cached buffer.
    pub fn with_trim_leading_silence(mut self, trim: bool) -> Self {
        self.trim_leading_silence = trim;
        self
    }

    /// Explicitly forces or disables mono downmixing on load.
    pub fn with_downmix_mono(mut self, mono: bool) -> Self {
        self.downmix_mono = Some(mono);
        self
    }

    /// Sets 3D attenuation min/max distances in meters.
    pub fn with_distances(mut self, min_distance: f32, max_distance: f32) -> Self {
        let min_d = min_distance.max(0.05);
        let max_d = max_distance.max(min_d + 0.1);
        self.spatial.min_distance = min_d;
        self.spatial.max_distance = max_d;
        self
    }

    /// Sets 3D stereo spatialization strength (`0.0..=1.0`).
    pub fn with_spatialization_strength(mut self, strength: f32) -> Self {
        self.spatial.spatialization_strength = strength.clamp(0.0, 1.0);
        self
    }

    /// Sets the 3D distance attenuation curve.
    pub fn with_attenuation(mut self, curve: AttenuationCurve) -> Self {
        self.spatial.attenuation = curve;
        self
    }
}

/// Live handle to a playing 2D or 3D sound instance.
///
/// Dropping a one-shot `SoundHandle` lets the sound finish playing naturally and automatically
/// releases any temporary 3D spatial track once playback ends. Dropping a looping `SoundHandle`
/// (created via [`AudioEngine::play_loop_2d`] or [`AudioEngine::play_loop_3d`]) smoothly fades
/// the loop out and frees its track automatically so ambient emitters never leak.
#[derive(Debug)]
pub struct SoundHandle {
    sound: StaticSoundHandle,
    spatial_track: Option<SpatialTrackHandle>,
    stop_on_drop: bool,
    stopped: bool,
}

impl SoundHandle {
    /// Smoothly fades this sound out to silence over `fade_secs` and stops it.
    pub fn stop_fade(&mut self, fade_secs: f32) {
        self.stopped = true;
        self.sound.stop(tween_from_secs(fade_secs));
    }

    /// Tweens the playing sound's volume in decibels over `tween_secs`.
    pub fn set_volume_db(&mut self, volume_db: f32, tween_secs: f32) {
        self.sound.set_volume(
            Decibels(volume_db.clamp(MIN_BUS_DB, 24.0)),
            tween_from_secs(tween_secs),
        );
    }

    /// Tweens the world-space 3D emitter position for spatial sounds (no-op for 2D sounds).
    pub fn set_position(&mut self, world_pos: Vec3, tween_secs: f32) {
        if let Some(track) = self.spatial_track.as_mut() {
            track.set_position(world_pos, tween_from_secs(tween_secs));
        }
    }

    /// Returns `true` if the sound is still advancing (playing, resuming, or fading out).
    pub fn is_playing(&self) -> bool {
        !matches!(
            self.sound.state(),
            PlaybackState::Stopped | PlaybackState::Paused
        )
    }
}

impl Drop for SoundHandle {
    fn drop(&mut self) {
        if self.stop_on_drop && !self.stopped {
            self.sound.stop(tween_from_secs(0.05));
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CacheKey {
    path: String,
    trim_leading_silence: bool,
    downmix_mono: bool,
}

struct LiveBackend {
    manager: AudioManager<DefaultBackend>,
    listener: ListenerHandle,
    reverb_send: SendTrackHandle,
    reverb_fx: ReverbHandle,
    weapons_track: TrackHandle,
    foley_track: TrackHandle,
    impacts_track: TrackHandle,
    ambience_track: TrackHandle,
    ui_track: TrackHandle,
}

impl LiveBackend {
    fn bus_track_mut(&mut self, bus: AudioBus) -> Option<&mut TrackHandle> {
        match bus {
            AudioBus::Master => None,
            AudioBus::Weapons => Some(&mut self.weapons_track),
            AudioBus::Foley => Some(&mut self.foley_track),
            AudioBus::Impacts => Some(&mut self.impacts_track),
            AudioBus::Ambience => Some(&mut self.ambience_track),
            AudioBus::Ui => Some(&mut self.ui_track),
        }
    }
}

/// Game-agnostic 2D/3D audio engine backed by [`kira`].
///
/// Always safe to construct and call: if no OS audio device is available or an asset file is
/// missing, the engine logs a single warning and degrades cleanly to a silent no-op.
pub struct AudioEngine {
    backend: Option<LiveBackend>,
    asset_root: Option<PathBuf>,
    cache: HashMap<CacheKey, StaticSoundData>,
    warned_missing: HashSet<String>,
    last_variant_by_group: HashMap<u64, usize>,
    bus_volumes_db: [f32; 6],
    environment: EnvironmentPreset,
    reverb_settings: ReverbSettings,
    rng_state: u64,
    capacity_warned: bool,
}

impl Default for AudioEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioEngine {
    /// Initializes the audio engine on the default OS audio device.
    ///
    /// If no audio output device is available (e.g. headless CI/testing), logs one warning
    /// and returns a valid silent no-op engine.
    pub fn new() -> Self {
        let initial_env = EnvironmentPreset::Outdoor;
        let reverb_settings = initial_env.reverb_settings();
        let bus_volumes_db = [
            -1.5, // Master (conservative headroom for overlapping full-auto bursts)
            0.0,  // Weapons
            0.0,  // Foley
            0.0,  // Impacts
            0.0,  // Ambience
            0.0,  // Ui
        ];

        let backend = match Self::init_backend(bus_volumes_db, reverb_settings) {
            Ok(b) => Some(b),
            Err(err) => {
                eprintln!(
                    "[WARN] ascilith::audio: no audio device available ({err}); running in silent mode."
                );
                None
            }
        };

        Self {
            backend,
            asset_root: None,
            cache: HashMap::new(),
            warned_missing: HashSet::new(),
            last_variant_by_group: HashMap::new(),
            bus_volumes_db,
            environment: initial_env,
            reverb_settings,
            rng_state: 0xA5C1_1174_9E37_79B9,
            capacity_warned: false,
        }
    }

    /// Creates a headless silent-mode engine without opening an OS audio stream (useful for tests).
    pub fn new_headless() -> Self {
        let initial_env = EnvironmentPreset::Outdoor;
        Self {
            backend: None,
            asset_root: None,
            cache: HashMap::new(),
            warned_missing: HashSet::new(),
            last_variant_by_group: HashMap::new(),
            bus_volumes_db: [-1.5, 0.0, 0.0, 0.0, 0.0, 0.0],
            environment: initial_env,
            reverb_settings: initial_env.reverb_settings(),
            rng_state: 0xA5C1_1174_9E37_79B9,
            capacity_warned: false,
        }
    }

    fn init_backend(
        bus_volumes_db: [f32; 6],
        reverb_settings: ReverbSettings,
    ) -> Result<LiveBackend, String> {
        // Gentle master bus limiter/compressor so rapid full-auto bursts never clip harshly.
        let main_track_builder = MainTrackBuilder::new()
            .volume(Decibels(bus_volumes_db[AudioBus::Master.index()]))
            .with_effect(
                CompressorBuilder::new()
                    .threshold(-3.0)
                    .ratio(8.0)
                    .attack_duration(Duration::from_millis(2))
                    .release_duration(Duration::from_millis(75))
                    .makeup_gain(Decibels(0.0))
                    .mix(Mix::WET),
            );

        let settings = AudioManagerSettings::<DefaultBackend> {
            capacities: Capacities {
                sub_track_capacity: 128,
                send_track_capacity: 16,
                clock_capacity: 8,
                modulator_capacity: 16,
                listener_capacity: 8,
            },
            main_track_builder,
            ..Default::default()
        };

        let mut manager =
            AudioManager::<DefaultBackend>::new(settings).map_err(|e| e.to_string())?;

        let listener = manager
            .add_listener(Vec3::ZERO, Quat::IDENTITY)
            .map_err(|e| e.to_string())?;

        let mut reverb_builder =
            SendTrackBuilder::new().volume(Decibels(reverb_settings.send_volume_db));
        let reverb_fx = reverb_builder.add_effect(
            ReverbBuilder::new()
                .feedback(reverb_settings.feedback)
                .damping(reverb_settings.damping)
                .stereo_width(reverb_settings.stereo_width)
                .mix(Mix::WET),
        );
        let reverb_send = manager
            .add_send_track(reverb_builder)
            .map_err(|e| e.to_string())?;

        let weapons_track = manager
            .add_sub_track(
                TrackBuilder::new()
                    .volume(Decibels(bus_volumes_db[AudioBus::Weapons.index()]))
                    .sub_track_capacity(128)
                    .sound_capacity(128)
                    .with_send(&reverb_send, Decibels(reverb_settings.weapons_send_db)),
            )
            .map_err(|e| e.to_string())?;

        let foley_track = manager
            .add_sub_track(
                TrackBuilder::new()
                    .volume(Decibels(bus_volumes_db[AudioBus::Foley.index()]))
                    .sub_track_capacity(128)
                    .sound_capacity(128)
                    .with_send(&reverb_send, Decibels(reverb_settings.foley_send_db)),
            )
            .map_err(|e| e.to_string())?;

        let impacts_track = manager
            .add_sub_track(
                TrackBuilder::new()
                    .volume(Decibels(bus_volumes_db[AudioBus::Impacts.index()]))
                    .sub_track_capacity(128)
                    .sound_capacity(128)
                    .with_send(&reverb_send, Decibels(reverb_settings.impacts_send_db)),
            )
            .map_err(|e| e.to_string())?;

        let ambience_track = manager
            .add_sub_track(
                TrackBuilder::new()
                    .volume(Decibels(bus_volumes_db[AudioBus::Ambience.index()]))
                    .sub_track_capacity(64)
                    .sound_capacity(64),
            )
            .map_err(|e| e.to_string())?;

        let ui_track = manager
            .add_sub_track(
                TrackBuilder::new()
                    .volume(Decibels(bus_volumes_db[AudioBus::Ui.index()]))
                    .sub_track_capacity(32)
                    .sound_capacity(64),
            )
            .map_err(|e| e.to_string())?;

        Ok(LiveBackend {
            manager,
            listener,
            reverb_send,
            reverb_fx,
            weapons_track,
            foley_track,
            impacts_track,
            ambience_track,
            ui_track,
        })
    }

    /// Returns `true` when an OS audio device is active, or `false` in silent headless mode.
    pub fn is_available(&self) -> bool {
        self.backend.is_some()
    }

    /// Sets an optional fallback root directory used when resolving relative asset paths.
    pub fn set_asset_root(&mut self, root: impl Into<PathBuf>) {
        self.asset_root = Some(root.into());
    }

    /// Clears recorded missing-asset warnings so hot-reloaded configs can retry newly added files.
    pub fn clear_missing_warnings(&mut self) {
        self.warned_missing.clear();
    }

    /// Updates the 3D spatial listener from a world position and orientation quaternion.
    ///
    /// Following Kira's right-handed convention, an unrotated (`Quat::IDENTITY`) listener faces
    /// `-Z` with `+X` to the right and `+Y` up. Use [`Self::update_listener_look_at`] when
    /// syncing directly from a camera eye and look target.
    pub fn update_listener(&mut self, position: Vec3, orientation: Quat) {
        let Some(backend) = self.backend.as_mut() else {
            return;
        };
        if !position.is_finite() || !orientation.is_finite() || orientation.length_squared() < 1e-6
        {
            return;
        }
        let orient = orientation.normalize();
        let tween = Tween {
            duration: Duration::from_millis(15),
            ..Default::default()
        };
        backend.listener.set_position(position, tween);
        backend.listener.set_orientation(orient, tween);
    }

    /// Updates the 3D spatial listener directly from camera `(eye, target, up)` vectors.
    pub fn update_listener_look_at(&mut self, eye: Vec3, target: Vec3, up: Vec3) {
        let orient = listener_orientation_from_look_at(eye, target, up);
        self.update_listener(eye, orient);
    }

    /// Preloads and caches an audio file (with default trimmed + mono 3D variant) so subsequent
    /// playback never touches disk. Returns `true` if the asset loaded or was already cached.
    pub fn preload(&mut self, path: &str) -> bool {
        self.preload_with_options(path, true, true)
    }

    /// Preloads and caches an audio file with explicit silence-trimming and mono-downmix options.
    pub fn preload_with_options(
        &mut self,
        path: &str,
        trim_leading_silence: bool,
        downmix_mono: bool,
    ) -> bool {
        self.get_or_load_sound(path, trim_leading_silence, downmix_mono)
            .is_some()
    }

    /// Returns the duration (in seconds) of a cached clip by normalized path, preferring the
    /// leading-silence-trimmed variant when available.
    pub fn clip_duration_secs(&self, path: &str) -> Option<f32> {
        let norm = normalize_asset_key(path);
        if norm.is_empty() {
            return None;
        }
        for (trim, mono) in [(true, true), (true, false), (false, true), (false, false)] {
            let key = CacheKey {
                path: norm.clone(),
                trim_leading_silence: trim,
                downmix_mono: mono,
            };
            if let Some(data) = self.cache.get(&key) {
                return Some(data.duration().as_secs_f32());
            }
        }
        None
    }

    /// Plays a 2D sound (non-spatialized) on `bus` (e.g. UI clicks or stereo ambience).
    pub fn play_2d(&mut self, bus: AudioBus, path: &str, params: PlayParams) -> Option<SoundHandle> {
        let downmix_mono = params.downmix_mono.unwrap_or(false);
        let data = self.get_or_load_sound(path, params.trim_leading_silence, downmix_mono)?;
        let configured = self.configure_sound_data(data, params, true);

        let backend = self.backend.as_mut()?;
        let play_res = match bus {
            AudioBus::Master => backend.manager.play(configured),
            _ => backend.bus_track_mut(bus)?.play(configured),
        };
        match play_res {
            Ok(sound) => Some(SoundHandle {
                sound,
                spatial_track: None,
                stop_on_drop: params.looping,
                stopped: false,
            }),
            Err(err) => {
                self.warn_capacity_once(&format!("2D play on {} failed: {err}", bus.label()));
                None
            }
        }
    }

    /// Plays a seamlessly looping stereo 2D sound on `bus` (preserving original stereo channels
    /// and loop boundary alignment without leading-silence trimming).
    pub fn play_loop_2d(
        &mut self,
        bus: AudioBus,
        path: &str,
        params: PlayParams,
    ) -> Option<SoundHandle> {
        let loop_params = PlayParams {
            looping: true,
            trim_leading_silence: false,
            downmix_mono: Some(false),
            ..params
        };
        self.play_2d(bus, path, loop_params)
    }

    /// Plays a 3D spatialized sound on `bus` at `world_pos`.
    ///
    /// Creates an auto-cleaning child spatial track under `bus` (`persist_until_sounds_finish`)
    /// so volume/reverb bus routing works automatically and finished one-shots never leak tracks.
    pub fn play_3d(
        &mut self,
        bus: AudioBus,
        path: &str,
        world_pos: Vec3,
        params: PlayParams,
    ) -> Option<SoundHandle> {
        if !world_pos.is_finite() {
            return None;
        }
        let downmix_mono = params.downmix_mono.unwrap_or(true);
        let data = self.get_or_load_sound(path, params.trim_leading_silence, downmix_mono)?;
        let configured = self.configure_sound_data(data, params, false);

        let backend = self.backend.as_mut()?;
        let listener_id = backend.listener.id();
        let builder = SpatialTrackBuilder::new()
            .persist_until_sounds_finish(true)
            .distances(SpatialTrackDistances {
                min_distance: params.spatial.min_distance.max(0.05),
                max_distance: params
                    .spatial
                    .max_distance
                    .max(params.spatial.min_distance + 0.1),
            })
            .attenuation_function(params.spatial.attenuation.to_kira_easing())
            .spatialization_strength(params.spatial.spatialization_strength.clamp(0.0, 1.0))
            .sound_capacity(2)
            .sub_track_capacity(0);

        let track_res = match bus {
            AudioBus::Master => backend
                .manager
                .add_spatial_sub_track(listener_id, world_pos, builder),
            _ => backend
                .bus_track_mut(bus)?
                .add_spatial_sub_track(listener_id, world_pos, builder),
        };

        let mut spatial_track = match track_res {
            Ok(t) => t,
            Err(err) => {
                self.warn_capacity_once(&format!(
                    "spatial track allocation on {} failed: {err}",
                    bus.label()
                ));
                return None;
            }
        };

        match spatial_track.play(configured) {
            Ok(sound) => Some(SoundHandle {
                sound,
                spatial_track: Some(spatial_track),
                stop_on_drop: params.looping,
                stopped: false,
            }),
            Err(err) => {
                self.warn_capacity_once(&format!("3D play on {} failed: {err}", bus.label()));
                None
            }
        }
    }

    /// Plays a seamlessly looping 3D spatialized sound on `bus` at `world_pos` with explicit
    /// attenuation distances `(min_dist, max_dist)`.
    ///
    /// Downmixes to mono on load for accurate directional panning, preserves loop boundary
    /// alignment (no leading-silence trimming), and cleans up its spatial track automatically
    /// when the returned [`SoundHandle`] is stopped or dropped.
    pub fn play_loop_3d(
        &mut self,
        bus: AudioBus,
        path: &str,
        world_pos: Vec3,
        min_dist: f32,
        max_dist: f32,
        params: PlayParams,
    ) -> Option<SoundHandle> {
        let loop_params = PlayParams {
            looping: true,
            trim_leading_silence: false,
            downmix_mono: Some(true),
            ..params
        }
        .with_distances(min_dist, max_dist);
        self.play_3d(bus, path, world_pos, loop_params)
    }

    /// Picks a non-repeating random entry from `paths` and plays it spatially at `world_pos`
    /// with the pitch and gain jitter configured in `params`.
    pub fn play_random_variant_3d(
        &mut self,
        bus: AudioBus,
        paths: &[String],
        world_pos: Vec3,
        params: PlayParams,
    ) -> Option<SoundHandle> {
        if paths.is_empty() {
            return None;
        }
        let group_key = hash_variant_group(paths);
        let last_idx = self.last_variant_by_group.get(&group_key).copied();
        let picked = pick_non_repeating_index(paths.len(), last_idx, &mut self.rng_state)?;
        self.last_variant_by_group.insert(group_key, picked);
        let path = &paths[picked];
        self.play_3d(bus, path, world_pos, params)
    }

    /// Sets the target volume (in decibels, clamped to `[-60.0, +12.0]`) of `bus` with a smooth tween.
    pub fn set_bus_volume_db(&mut self, bus: AudioBus, volume_db: f32, tween_secs: f32) {
        let clamped = volume_db.clamp(MIN_BUS_DB, MAX_BUS_DB);
        self.bus_volumes_db[bus.index()] = clamped;
        let Some(backend) = self.backend.as_mut() else {
            return;
        };
        let tween = tween_from_secs(tween_secs);
        match bus {
            AudioBus::Master => backend.manager.main_track().set_volume(Decibels(clamped), tween),
            _ => {
                if let Some(track) = backend.bus_track_mut(bus) {
                    track.set_volume(Decibels(clamped), tween);
                }
            }
        }
    }

    /// Returns the last configured volume (in decibels) of `bus`.
    pub fn bus_volume_db(&self, bus: AudioBus) -> f32 {
        self.bus_volumes_db[bus.index()]
    }

    /// Smoothly tweens the shared reverb send track and per-bus send weights to `preset`.
    pub fn set_environment_reverb(&mut self, preset: EnvironmentPreset, tween_secs: f32) {
        self.environment = preset;
        self.set_reverb_settings(preset.reverb_settings(), tween_secs);
    }

    /// Returns the active [`EnvironmentPreset`].
    pub fn environment_preset(&self) -> EnvironmentPreset {
        self.environment
    }

    /// Smoothly tweens custom [`ReverbSettings`] onto the shared reverb send track.
    pub fn set_reverb_settings(&mut self, settings: ReverbSettings, tween_secs: f32) {
        self.reverb_settings = settings;
        let Some(backend) = self.backend.as_mut() else {
            return;
        };
        let tween = tween_from_secs(tween_secs);
        backend
            .reverb_send
            .set_volume(Decibels(settings.send_volume_db.clamp(MIN_BUS_DB, 6.0)), tween);
        backend
            .reverb_fx
            .set_feedback(settings.feedback.clamp(0.0, 0.98), tween);
        backend
            .reverb_fx
            .set_damping(settings.damping.clamp(0.0, 1.0), tween);
        backend
            .reverb_fx
            .set_stereo_width(settings.stereo_width.clamp(0.0, 1.0), tween);

        let reverb_id = backend.reverb_send.id();
        let _ = backend
            .weapons_track
            .set_send(reverb_id, Decibels(settings.weapons_send_db), tween);
        let _ = backend
            .foley_track
            .set_send(reverb_id, Decibels(settings.foley_send_db), tween);
        let _ = backend
            .impacts_track
            .set_send(reverb_id, Decibels(settings.impacts_send_db), tween);
    }

    /// Returns the active [`ReverbSettings`].
    pub fn reverb_settings(&self) -> ReverbSettings {
        self.reverb_settings
    }

    fn configure_sound_data(
        &mut self,
        base: StaticSoundData,
        params: PlayParams,
        apply_panning: bool,
    ) -> StaticSoundData {
        let vol_jitter = if params.volume_jitter_db > 1e-5 {
            next_signed_f32(&mut self.rng_state) * params.volume_jitter_db
        } else {
            0.0
        };
        let pitch_jitter = if params.pitch_jitter > 1e-5 {
            next_signed_f32(&mut self.rng_state) * params.pitch_jitter
        } else {
            0.0
        };

        let final_db = (params.volume_db + vol_jitter).clamp(MIN_BUS_DB, 24.0);
        let final_rate = ((params.playback_rate + pitch_jitter) as f64).clamp(0.25, 4.0);

        let mut sound = base
            .volume(Decibels(final_db))
            .playback_rate(PlaybackRate(final_rate));

        if apply_panning {
            sound = sound.panning(Panning(params.panning.clamp(-1.0, 1.0)));
        }
        if params.looping {
            sound = sound.loop_region(..);
        }
        if params.start_position_secs > 1e-4 {
            let dur = sound.duration().as_secs_f64();
            if dur > 0.05 {
                let offset = (params.start_position_secs as f64) % dur;
                sound = sound.start_position(PlaybackPosition::Seconds(offset));
            }
        }
        if params.fade_in_secs > 1e-4 {
            sound = sound.fade_in_tween(tween_from_secs(params.fade_in_secs));
        }
        sound
    }

    fn resolve_path(&self, normalized: &str) -> PathBuf {
        let direct = Path::new(normalized);
        if direct.exists() {
            return direct.to_path_buf();
        }
        if let Some(root) = &self.asset_root {
            let joined = root.join(normalized);
            if joined.exists() {
                return joined;
            }
        }
        direct.to_path_buf()
    }

    fn get_or_load_sound(
        &mut self,
        raw_path: &str,
        trim_leading_silence: bool,
        downmix_mono: bool,
    ) -> Option<StaticSoundData> {
        let norm = normalize_asset_key(raw_path);
        if norm.is_empty() {
            return None;
        }
        let key = CacheKey {
            path: norm.clone(),
            trim_leading_silence,
            downmix_mono,
        };
        if let Some(cached) = self.cache.get(&key) {
            return Some(cached.clone());
        }
        if self.warned_missing.contains(&norm) {
            return None;
        }

        let resolved = self.resolve_path(&norm);
        if !resolved.is_file() {
            if self.warned_missing.insert(norm.clone()) {
                eprintln!(
                    "[WARN] ascilith::audio: missing sound asset '{}' (resolved: {}); skipping silently.",
                    raw_path,
                    resolved.display()
                );
            }
            return None;
        }

        match StaticSoundData::from_file(&resolved) {
            Ok(raw_data) => {
                let processed = preprocess_sound_data(
                    raw_data,
                    trim_leading_silence,
                    DEFAULT_SILENCE_TRIM_THRESHOLD_DB,
                    downmix_mono,
                );
                self.cache.insert(key, processed.clone());
                Some(processed)
            }
            Err(err) => {
                if self.warned_missing.insert(norm) {
                    eprintln!(
                        "[WARN] ascilith::audio: failed to decode '{}' ({err}); skipping silently.",
                        resolved.display()
                    );
                }
                None
            }
        }
    }

    fn warn_capacity_once(&mut self, msg: &str) {
        if !self.capacity_warned {
            self.capacity_warned = true;
            eprintln!("[WARN] ascilith::audio: {msg}");
        }
    }
}

/// Normalizes an audio asset path into a stable cache key.
///
/// Trims surrounding whitespace, converts Windows backslashes to forward slashes, strips
/// redundant `./` prefixes, and collapses repeated `/` separators.
pub fn normalize_asset_key(path: &str) -> String {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let slash_norm = trimmed.replace('\\', "/");
    let mut parts: Vec<&str> = Vec::new();
    let leading_slash = slash_norm.starts_with('/');
    for seg in slash_norm.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        parts.push(seg);
    }
    let joined = parts.join("/");
    if leading_slash && !joined.is_empty() {
        format!("/{joined}")
    } else {
        joined
    }
}

/// Converts decibels (dBFS) to a positive linear amplitude threshold.
pub fn db_to_linear(db: f32) -> f32 {
    10.0_f32.powf(db / 20.0)
}

/// Returns the index of the first audio frame whose peak absolute channel sample reaches
/// or exceeds `threshold_db` (e.g. `-55.0 dB`).
///
/// Returns `frames.len()` when every frame falls below the threshold.
pub fn find_leading_silence_end(frames: &[Frame], threshold_db: f32) -> usize {
    let threshold = db_to_linear(threshold_db);
    for (idx, frame) in frames.iter().enumerate() {
        let peak = frame.left.abs().max(frame.right.abs());
        if peak >= threshold {
            return idx;
        }
    }
    frames.len()
}

/// Strips leading frames quieter than `threshold_db` and optionally downmixes stereo frames
/// to mono for accurate 3D spatialization.
///
/// When `downmix_mono` is `true`, checks stereo phase correlation first: normal in-phase
/// stereo averages `(L + R) * 0.5`, while strongly anti-phase stereo (`corr < -0.75`) selects
/// the clean left channel instead of cancelling out.
pub fn preprocess_frames(
    frames: &[Frame],
    trim_leading_silence: bool,
    threshold_db: f32,
    downmix_mono: bool,
) -> Vec<Frame> {
    let start = if trim_leading_silence {
        let idx = find_leading_silence_end(frames, threshold_db);
        if idx >= frames.len() { 0 } else { idx }
    } else {
        0
    };
    let slice = &frames[start..];
    if downmix_mono {
        if stereo_phase_correlation(slice) < -0.75 {
            slice.iter().map(|f| Frame::from_mono(f.left)).collect()
        } else {
            slice.iter().map(|f| f.as_mono()).collect()
        }
    } else {
        slice.to_vec()
    }
}

/// Computes Pearson correlation (`-1.0..=+1.0`) between left and right stereo channels.
/// Returns `+1.0` for silent or already-mono signals.
pub fn stereo_phase_correlation(frames: &[Frame]) -> f32 {
    let mut sum_lr = 0.0_f64;
    let mut sum_ll = 0.0_f64;
    let mut sum_rr = 0.0_f64;
    for f in frames {
        let l = f.left as f64;
        let r = f.right as f64;
        sum_lr += l * r;
        sum_ll += l * l;
        sum_rr += r * r;
    }
    let denom = (sum_ll * sum_rr).sqrt();
    if denom <= 1e-12 {
        1.0
    } else {
        (sum_lr / denom).clamp(-1.0, 1.0) as f32
    }
}

fn preprocess_sound_data(
    mut data: StaticSoundData,
    trim_leading_silence: bool,
    threshold_db: f32,
    downmix_mono: bool,
) -> StaticSoundData {
    if !trim_leading_silence && !downmix_mono {
        return data;
    }
    let processed = preprocess_frames(
        &data.frames,
        trim_leading_silence,
        threshold_db,
        downmix_mono,
    );
    data.frames = Arc::from(processed);
    data.slice = None;
    data
}

/// Computes Kira's right-handed listener orientation quaternion (`-Z` forward, `+X` right, `+Y` up)
/// from camera `eye`, `target`, and `up` vectors.
pub fn listener_orientation_from_look_at(eye: Vec3, target: Vec3, up: Vec3) -> Quat {
    let forward = (target - eye).try_normalize().unwrap_or(Vec3::NEG_Z);
    let up_hint = if up.is_finite() && up.length_squared() > 1e-6 {
        up.normalize()
    } else {
        Vec3::Y
    };
    let safe_up = if forward.dot(up_hint).abs() > 0.999 {
        Vec3::Z
    } else {
        up_hint
    };
    let right = forward.cross(safe_up).try_normalize().unwrap_or(Vec3::X);
    let true_up = right.cross(forward).try_normalize().unwrap_or(Vec3::Y);
    // Unrotated listener faces -Z, so local +Z maps to -forward.
    Quat::from_mat3(&Mat3::from_cols(right, true_up, -forward)).normalize()
}

/// Selects a random index in `0..len` that never equals `last_index` when `len >= 2`.
pub fn pick_non_repeating_index(
    len: usize,
    last_index: Option<usize>,
    rng_state: &mut u64,
) -> Option<usize> {
    if len == 0 {
        return None;
    }
    if len == 1 {
        return Some(0);
    }
    let rand = next_u64(rng_state) as usize;
    match last_index {
        Some(prev) if prev < len => {
            let pick = rand % (len - 1);
            Some(if pick >= prev { pick + 1 } else { pick })
        }
        _ => Some(rand % len),
    }
}

fn tween_from_secs(secs: f32) -> Tween {
    let clamped = if secs.is_finite() && secs > 0.0 {
        secs
    } else {
        0.0
    };
    Tween {
        duration: Duration::from_secs_f32(clamped),
        ..Default::default()
    }
}

fn next_u64(state: &mut u64) -> u64 {
    // SplitMix64 step: fast, zero-dependency, uniform low bits.
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn next_signed_f32(state: &mut u64) -> f32 {
    let u = ((next_u64(state) >> 40) as f32) / ((1u32 << 24) as f32);
    u * 2.0 - 1.0
}

fn hash_variant_group(paths: &[String]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for p in paths {
        let norm = normalize_asset_key(p);
        for b in norm.bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        h ^= 0xFF;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_asset_key_handles_slashes_dots_and_whitespace() {
        assert_eq!(
            normalize_asset_key(r"  .\assets\audio\\weapons\8.7x49\87x49 Single.wav  "),
            "assets/audio/weapons/8.7x49/87x49 Single.wav"
        );
        assert_eq!(
            normalize_asset_key("./assets/./audio//shared/AK Rack WAV.wav"),
            "assets/audio/shared/AK Rack WAV.wav"
        );
        assert_eq!(normalize_asset_key("   "), "");
        assert_eq!(
            normalize_asset_key("/abs/path//file.ogg"),
            "/abs/path/file.ogg"
        );
    }

    #[test]
    fn leading_silence_trim_and_mono_downmix_math_is_exact() {
        let threshold_db = DEFAULT_SILENCE_TRIM_THRESHOLD_DB; // -55 dB (~0.001778)
        let quiet = db_to_linear(-70.0);
        let loud = db_to_linear(-12.0);

        let frames = vec![
            Frame::ZERO,
            Frame::new(quiet, -quiet),
            Frame::new(quiet * 0.5, quiet * 0.5),
            Frame::new(loud, 0.0), // index 3: first audible frame
            Frame::new(-0.2, 0.6),
            Frame::new(0.0, 0.0), // trailing silence preserved
        ];

        assert_eq!(find_leading_silence_end(&frames, threshold_db), 3);

        let trimmed_stereo = preprocess_frames(&frames, true, threshold_db, false);
        assert_eq!(trimmed_stereo.len(), 3);
        assert_eq!(trimmed_stereo[0], Frame::new(loud, 0.0));
        assert_eq!(trimmed_stereo[1], Frame::new(-0.2, 0.6));

        let trimmed_mono = preprocess_frames(&frames, true, threshold_db, true);
        assert_eq!(trimmed_mono.len(), 3);
        assert!((trimmed_mono[0].left - loud * 0.5).abs() < 1e-6);
        assert!((trimmed_mono[0].right - loud * 0.5).abs() < 1e-6);
        assert!((trimmed_mono[1].left - 0.2).abs() < 1e-6);
        assert!((trimmed_mono[1].right - 0.2).abs() < 1e-6);

        // Completely silent buffer does not panic and retains original frames rather than emptying
        let all_silent = vec![Frame::ZERO; 16];
        assert_eq!(find_leading_silence_end(&all_silent, threshold_db), 16);
        let kept = preprocess_frames(&all_silent, true, threshold_db, false);
        assert_eq!(kept.len(), 16);
    }

    #[test]
    fn non_repeating_variant_selection_never_repeats_consecutive_indices() {
        let mut rng = 0x1234_5678_9ABC_DEF0;
        assert_eq!(pick_non_repeating_index(0, None, &mut rng), None);
        assert_eq!(pick_non_repeating_index(1, Some(0), &mut rng), Some(0));

        for len in [2usize, 3, 5] {
            let mut last = None;
            let mut seen = vec![false; len];
            for _ in 0..200 {
                let next = pick_non_repeating_index(len, last, &mut rng).unwrap();
                assert!(next < len);
                if let Some(prev) = last {
                    assert_ne!(
                        next, prev,
                        "variant index repeated consecutively for len={len}"
                    );
                }
                seen[next] = true;
                last = Some(next);
            }
            assert!(
                seen.iter().all(|&s| s),
                "all variants should be visited for len={len}: {seen:?}"
            );
        }
    }

    #[test]
    fn listener_orientation_aligns_negative_z_to_camera_forward() {
        let q_pos_z = listener_orientation_from_look_at(Vec3::ZERO, Vec3::Z, Vec3::Y);
        let fwd = q_pos_z * Vec3::NEG_Z;
        let right = q_pos_z * Vec3::X;
        assert!((fwd - Vec3::Z).length() < 1e-5, "fwd={fwd:?}");
        assert!((right - Vec3::NEG_X).length() < 1e-5, "right={right:?}");

        let q_pos_x = listener_orientation_from_look_at(Vec3::ZERO, Vec3::X, Vec3::Y);
        let fwd_x = q_pos_x * Vec3::NEG_Z;
        let right_x = q_pos_x * Vec3::X;
        assert!((fwd_x - Vec3::X).length() < 1e-5, "fwd_x={fwd_x:?}");
        assert!((right_x - Vec3::Z).length() < 1e-5, "right_x={right_x:?}");

        // Verify Kira's ear-cone dot product across front/left/right/rear around an emitter at (0,0,-5):
        // dead-ahead must be centered and louder than rear, while left/right pan cleanly to matching ears.
        let ear_angle = std::f32::consts::FRAC_PI_8;
        let base_left_dir = Quat::from_rotation_y(-ear_angle) * Vec3::NEG_X;
        let base_right_dir = Quat::from_rotation_y(ear_angle) * Vec3::X;
        let emitter_dir = Vec3::NEG_Z;

        let eval_ears = |look_dir: Vec3| -> (f32, f32) {
            let orient = listener_orientation_from_look_at(Vec3::ZERO, look_dir, Vec3::Y);
            let l = ((orient * base_left_dir).dot(emitter_dir) + 1.0) * 0.5;
            let r = ((orient * base_right_dir).dot(emitter_dir) + 1.0) * 0.5;
            (l, r)
        };
        let (fl, fr) = eval_ears(Vec3::NEG_Z); // looking straight at emitter
        let (bl, br) = eval_ears(Vec3::Z); // emitter behind listener
        let (ll, lr) = eval_ears(Vec3::X); // looking right -> emitter on LEFT
        let (rl, rr) = eval_ears(Vec3::NEG_X); // looking left -> emitter on RIGHT

        assert!((fl - fr).abs() < 1e-5 && fl > 0.65, "front=({fl},{fr})");
        assert!((bl - br).abs() < 1e-5 && fl > bl + 0.30, "front={fl} rear={bl}");
        assert!(ll > 0.90 && lr < 0.10, "left=({ll},{lr})");
        assert!(rr > 0.90 && rl < 0.10, "right=({rl},{rr})");
    }

    #[test]
    fn anti_phase_stereo_downmix_preserves_signal_instead_of_cancelling() {
        let anti_phase = vec![
            Frame::new(0.5, -0.5),
            Frame::new(-0.8, 0.8),
            Frame::new(0.3, -0.3),
        ];
        assert!(stereo_phase_correlation(&anti_phase) < -0.99);
        let mono = preprocess_frames(&anti_phase, false, DEFAULT_SILENCE_TRIM_THRESHOLD_DB, true);
        assert!((mono[0].left - 0.5).abs() < 1e-6);
        assert!((mono[0].right - 0.5).abs() < 1e-6);
        assert!((mono[1].left + 0.8).abs() < 1e-6);
    }

    #[test]
    fn headless_engine_degrades_gracefully_on_missing_and_empty_assets() {
        let mut audio = AudioEngine::new_headless();
        assert!(!audio.is_available());
        assert!(!audio.preload(""));
        assert!(!audio.preload("   "));
        assert!(!audio.preload("nonexistent/missing_sound.wav"));
        assert!(audio.clip_duration_secs("nonexistent/missing_sound.wav").is_none());
        assert!(audio.play_2d(AudioBus::Ui, "nonexistent/missing_sound.wav", PlayParams::new()).is_none());
        assert!(
            audio
                .play_3d(
                    AudioBus::Weapons,
                    "nonexistent/missing_sound.wav",
                    Vec3::ZERO,
                    PlayParams::new()
                )
                .is_none()
        );
        assert!(
            audio
                .play_loop_2d(
                    AudioBus::Ambience,
                    "nonexistent/missing_loop.ogg",
                    PlayParams::new()
                )
                .is_none()
        );
        assert!(
            audio
                .play_loop_3d(
                    AudioBus::Ambience,
                    "nonexistent/missing_loop.wav",
                    Vec3::ZERO,
                    2.0,
                    20.0,
                    PlayParams::new()
                )
                .is_none()
        );

        audio.set_bus_volume_db(AudioBus::Weapons, -6.5, 0.1);
        assert!((audio.bus_volume_db(AudioBus::Weapons) - (-6.5)).abs() < 1e-5);
        audio.set_environment_reverb(EnvironmentPreset::IndoorBunker, 0.25);
        assert_eq!(audio.environment_preset(), EnvironmentPreset::IndoorBunker);
    }
}
