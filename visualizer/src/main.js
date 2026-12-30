import { DecisionPanel } from './DecisionPanel.js';
/**
 * AI Commanders - Tactical Battle Visualizer
 * Main entry point - orchestrates all components
 */

import { BattleLoader } from './BattleLoader.js';
import { fetchRecording, readRecordingFile } from './RecordingCodec.js';
import { demos, HOSTED, showFileSelector } from './ReplayGallery.js';
import { MobileReplay } from './MobileReplay.js';
import { frameMeter } from './FrameMeter.js';
import { Interpolator } from './Interpolator.js';
import { SceneManager } from './SceneManager.js';
import { TimeController } from './TimeController.js';
import { CameraController } from './CameraController.js';
import { stepHighlight } from './Director.js';
import { ContactOverlay, pickShip } from './ContactOverlay.js';
import { initialLabelMode, saveLabelMode, nextLabelMode } from './TacticalLayout.js';
import {
  LOST_AFTER_FAILURES, backoffDelay, checkpointNumber, classifyVerdict, defaultMaxLag,
  newLiveClientId, recordingQuery,
  deliberationProgress, formatClock, liveDelay, liveStartTime, newBattleReason, nextCheckpointAfter,
  paceLiveHead
} from './LiveSession.js';
import { ConnectionCard, DeliberationCard, DirectorChip, EndCard } from './LiveCards.js';
import { DraftSplash, normaliseDraftEntry } from './DraftSplash.js';
import { OffscreenIndicators } from './OffscreenIndicators.js';
import { generateShipSVG, getShipClassName, SHIP_SILHOUETTES } from './shipSilhouettes.js';
import { TrajectoryPredictor } from './TrajectoryPredictor.js';
import { TrackModeControl } from './TrackModeControl.js';
import { Tracks } from './render/Tracks.js';
import { TrackHud } from './TrackHud.js';
import { latestWreckEnd } from './render/Explosion.js';
import { fitBattleTitle } from './TitleFit.js';
import { updateRegistryHeat } from './HeatHud.js';
import { CombatLog } from './CombatLog.js';
import { CommsFeed, commsToggle } from './CommsFeed.js';
import { KillFeed } from './KillFeed.js';
import { Registry } from './Registry.js';
import { Scoreboard, ResultBanner, resultBannerDue, endCause } from './Scoreboard.js';
import { fittingsAt } from './FittingsIndex.js';
import { FittingsCard } from './FittingsHud.js';
import { TimelineMarkers } from './TimelineMarkers.js';
import { setStyle, setText, showLightbox } from './hudDom.js';
import { freeViewFrame, refreshPanels, viewInsets, watchPanels } from './ViewInsets.js';
import { HullInspector } from './HullInspector.js';
import { ShipCutaway3D } from './ShipCutaway3D.js';
import { ApproachView, computeRelayScoreAt } from './ApproachView.js';
import { detonationTime, marksUpTo, reactorFailureAt, shipDetonationTime } from './DamageTimeline.js';

const SCALE_LABELS = { auto: 'AUTO', true: 'TRUE', cinematic: 'CINE' };
const SCALE_TITLES = {
  auto: 'Hull scale AUTO: real size up close, a readable floor at distance',
  true: 'Hull scale TRUE: always the real 65-275 m hull; contact markers at distance',
  cinematic: 'Hull scale CINEMATIC: hulls drawn about 60x oversize at every range'
};

class BattleVisualizer {
  constructor() {
    // Core components
    this.loader = null;
    this.scene = null;
    this.timeController = null;
    this.cameraController = null;

    // State
    this.isInitialized = false;
    // The speed the viewer picked. Lives here, not on the TimeController:
    // a speed chosen before the battle loads (live draft, connecting, a
    // battle switch, the file selector) must carry into the next one.
    this.playbackSpeed = 1.0;
    this.live = null; // Live-mode state; null when replaying a saved recording
    this.selectedShipId = null;
    this.lastTime = 0;
    this.lastHitEventTime = 0; // Track hit events for visual effects
    this.lastDestructionTime = 0; // Track destruction events for scrubbing
    this.lastMomentTime = 0; // Track torpedo/muzzle visual moments
    this.currentState = null;

    // DOM elements
    this.elements = {};

    // Animation
    this.animationId = null;
  }

  /**
   * Initialize the visualizer
   */
  init() {
    this.cacheElements();
    this.decisions = new DecisionPanel(this);
    this.initHud();   // scoreboard, kill feed, command net, combat log, registry, timeline markers
    this.contacts = new ContactOverlay(document.getElementById('shipContacts'), id => this.selectShip(id),
      ids => this.mobile.showGroup(ids));
    // Label density (L): auto / minimal / full; ?labels= for one page load, else the saved choice
    let storage = null;
    try { storage = window.localStorage; } catch { /* blocked storage */ }
    this.setLabelMode(initialLabelMode(window.location.search, storage), false);
    this.setupEventListeners();
    // Trajectory tracks: T / playback-bar button; live PATHS mirrors it
    this.trackControl = new TrackModeControl({
      button: document.getElementById('tracksBtn'),
      isLive: () => !!this.live && !this.live.ended,
      onChange: mode => { if (this.live) { this.live.showPaths = mode !== 'off'; this.updateLiveHud(); } }
    });
    this.trackHud = new TrackHud({ root: document.getElementById('trackHud') });   // countdown, legend, Shift+T scope
    this.initLiveUi();
    this.mobile = new MobileReplay(this);
    this.hideLoading();
  }

  /**
   * Cache DOM elements for performance
   */
  cacheElements() {
    this.elements = {
      // Canvas
      canvas: document.getElementById('canvas'),

      // Overlays
      loading: document.getElementById('loading'),
      loadingStatus: document.getElementById('loadingStatus'),
      loadingProgress: document.getElementById('loadingProgress'),
      fileSelector: document.getElementById('fileSelector'),

      // Header
      battleName: document.getElementById('battleName'),
      missionTime: document.getElementById('missionTime'),

      // Ship registry
      alphaShips: document.getElementById('alphaShips'),
      betaShips: document.getElementById('betaShips'),

      // Ship telemetry
      shipTelemetry: document.getElementById('shipTelemetry'),
      shipName: document.getElementById('shipName'),
      shipClass: document.getElementById('shipClass'),
      shipDesignation: document.getElementById('shipDesignation'),
      hullBar: document.getElementById('hullBar'),
      hullValue: document.getElementById('hullValue'),
      thrustBar: document.getElementById('thrustBar'),
      thrustValue: document.getElementById('thrustValue'),
      targetValue: document.getElementById('targetValue'),
      maneuverValue: document.getElementById('maneuverValue'),
      positionValue: document.getElementById('positionValue'),
      velocityValue: document.getElementById('velocityValue'),
      closeTelemetry: document.getElementById('closeTelemetry'),

      // Armor elements
      armorNose: document.getElementById('armorNose'),
      armorLateral: document.getElementById('armorLateral'),
      armorTail: document.getElementById('armorTail'),
      armorNoseBar: document.getElementById('armorNoseBar'),
      armorLateralBar: document.getElementById('armorLateralBar'),
      armorTailBar: document.getElementById('armorTailBar'),
      armorNoseValue: document.getElementById('armorNoseValue'),
      armorLateralValue: document.getElementById('armorLateralValue'),
      armorTailValue: document.getElementById('armorTailValue'),
      armorPanelGrid: document.getElementById('armorPanelGrid'),

      // Module grid
      moduleGrid: document.getElementById('moduleGrid'),

      // Camera buttons
      followBtn: document.getElementById('followBtn'),
      orbitBtn: document.getElementById('orbitBtn'),
      freeBtn: document.getElementById('freeBtn'),

      // Playback
      playPauseBtn: document.getElementById('playPauseBtn'),
      timeline: document.getElementById('timeline'),
      timelineProgress: document.getElementById('timelineProgress'),
      timelineHandle: document.getElementById('timelineHandle'),
      timeInput: document.getElementById('timeInput'),
      totalTime: document.getElementById('totalTime'),

      // Event log
      eventLog: document.getElementById('eventLog'),
      eventList: document.getElementById('eventList'),
      collapseEventLog: document.getElementById('collapseEventLog'),

      loadNewBtn: document.getElementById('loadNewBtn'),

      // Live mode
      liveHud: document.getElementById('liveHud'),
      liveDot: document.getElementById('liveDot'),
      liveStatusText: document.getElementById('liveStatusText'),
      liveFollowBtn: document.getElementById('liveFollowBtn'),
      livePathsBtn: document.getElementById('livePathsBtn'),
      checkpointMarker: document.getElementById('checkpointMarker'),
      checkpointLabel: document.getElementById('checkpointLabel'),
    };
  }

  /**
   * Setup all event listeners
   */
  setupEventListeners() {
    document.getElementById('burnBtn')?.addEventListener('click', e => this.jumpToBurn(!e.shiftKey));
    document.getElementById('fleetViewBtn').addEventListener('click', () => this.showFleetView());
    document.getElementById('approachBtn')?.addEventListener('click', () => this.approachView?.toggle());
    document.getElementById('relayBadge')?.addEventListener('click', () => {
      if (!this.scene?.relayGroup) return;
      const inspect = this.cameraController.relayView === 'zone';
      this.deselectShip();
      this.cameraController.focusRelay(inspect, this.directorFrame(true));
    });
    document.getElementById('contactsBtn').addEventListener('click', () => this.cycleLabelMode());
    document.getElementById('scaleBtn')?.addEventListener('click', () => this.cycleScaleMode());
    // Load new recording button
    this.elements.loadNewBtn?.addEventListener('click', () => {
      this.resetAndShowFileSelector();
    });

    // Live HUD toggles
    this.elements.liveFollowBtn?.addEventListener('click', () => {
      if (this.live) this.setLiveFollow(!this.live.follow);
    });
    this.elements.livePathsBtn?.addEventListener('click', () => {
      if (this.live) this.setLivePaths(!this.live.showPaths);
    });

    // Playback controls
    this.elements.playPauseBtn.addEventListener('click', () => {
      this.togglePlayback();
    });

    this.elements.timeline.addEventListener('input', (e) => {
      if (this.timeController) {
        this.setLiveFollow(false); // manual scrub releases the live head
        const percent = e.target.value / 1000;
        this.timeController.seekPercent(percent);
      }
    });

    // Speed buttons
    document.querySelectorAll('.speed-btn').forEach(btn => {
      btn.addEventListener('click', (e) => {
        const speed = parseFloat(e.target.dataset.speed);
        this.setPlaybackSpeed(speed);
        document.querySelectorAll('.speed-btn').forEach(b => b.classList.remove('active'));
        e.target.classList.add('active');
      });
    });

    // Camera mode buttons
    for (const mode of ['follow', 'orbit', 'free']) {
      this.elements[mode + 'Btn'].addEventListener('click', () => {
        if (this.mobile.active) this.mobile.show('');
        if (mode === 'orbit') this.trackShip(this.selectedShipId);
        else this.setCameraMode(mode);
      });
    }

    // Close telemetry panel
    this.elements.closeTelemetry.addEventListener('click', () => {
      if (this.mobile.active) this.mobile.show('');
      else this.deselectShip();
    });

    // OrbitControls handles the gesture itself. Only a short, single-pointer
    // tap may select a hull. A tap to dismiss a drawer is consumed once.
    let tap = null;
    const canvas = this.elements.canvas;
    const notice = document.getElementById('graphicsNotice');
    document.getElementById('leaveGraphics').onclick = () => this.resetAndShowFileSelector();
    // Mobile browsers may reclaim the GPU while a tab is in the background.
    // Freeze playback in place and keep the loaded file and camera intact.
    canvas.addEventListener('webglcontextlost', e => {
      if (!this.scene) return;
      e.preventDefault();
      tap = null;
      this.graphicsLost = true;
      notice.classList.remove('hidden');
      this.scene.releaseGraphics();
    });
    canvas.addEventListener('webglcontextrestored', () => {
      const scene = this.scene;
      // Run after WebGLRenderer's own restore listener has initialized GL.
      requestAnimationFrame(() => {
        if (!scene || scene !== this.scene || !this.graphicsLost || scene.renderer.getContext().isContextLost()) return;
        try {
          scene.restoreGraphics();
          this.graphicsLost = false;
          this.resizeBattleView();
          notice.classList.add('hidden');
        } catch (error) {
          console.error('Unable to restore the battle view:', error);
          this.teardownBattle();
          showFileSelector('The browser could not restore 3D graphics. Try opening the replay again.');
        }
      });
    });
    canvas.addEventListener('pointerdown', e => {
      tap = e.isPrimary && e.button === 0 && this.isInitialized && !this.scene.cleanView
        ? { id: e.pointerId, x: e.clientX, y: e.clientY, t: e.timeStamp } : null;
    });
    canvas.addEventListener('pointermove', e => {
      if (tap && Math.hypot(e.clientX - tap.x, e.clientY - tap.y) > 8) tap = null;
    });
    canvas.addEventListener('pointercancel', () => { tap = null; });
    canvas.addEventListener('pointerup', e => {
      const start = tap;
      tap = null;
      if (!start || e.pointerId !== start.id || e.timeStamp - start.t > 550 ||
          Math.hypot(e.clientX - start.x, e.clientY - start.y) > 8) return;
      if (this.mobile.active && this.mobile.panel) { this.mobile.show(''); return; }
      const id = pickShip(this.scene, e.clientX, e.clientY, e.pointerType === 'touch' ? 22 : 8);
      if (id && (id !== this.selectedShipId || this.cameraController.mode === 'free')) this.selectShip(id);
    });

    // Collapse event log
    this.elements.collapseEventLog?.addEventListener('click', (e) => {
      e.stopPropagation();
      this.elements.eventLog.classList.toggle('collapsed');
      this.elements.collapseEventLog.textContent =
        this.elements.eventLog.classList.contains('collapsed') ? '+' : '−';
    });

    // Time input - seek to entered timestamp
    this.elements.timeInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        this.seekToInputTime();
        this.elements.timeInput.blur();
      } else if (e.key === 'Escape') {
        // Reset to current time on Escape
        this.elements.timeInput.value = this.formatTime(this.timeController?.currentTime || 0);
        this.elements.timeInput.blur();
      }
    });

    this.elements.timeInput.addEventListener('blur', () => {
      this.seekToInputTime();
    });

    // Keyboard shortcuts
    document.addEventListener('keydown', (e) => {
      if (!this.elements.fileSelector.classList.contains('hidden')) return;
      if (this.hullInspector?.open) return;
      if (this.draftSplash?.mode === 'replay') {
        if (e.code === 'Escape') {
          e.preventDefault();
          this.draftSplash.hide();
          this.approachView.enterBattle();
        }
        return;
      }
      if (this.approachView?.open) {
        if (e.code === 'Escape' || e.code === 'KeyO') {
          e.preventDefault();
          this.approachView.setOpen(false);
        } else if (e.code === 'Space' && e.target.tagName !== 'BUTTON') {
          e.preventDefault();
          this.approachView.togglePlay();
        } else if (e.target.tagName !== 'INPUT' && ['ArrowLeft', 'ArrowRight'].includes(e.code)) {
          e.preventDefault();
          this.approachView.pause();
          this.approachView.seek(this.approachView.currentTime + (e.code === 'ArrowLeft' ? -5 : 5));
        }
        return;
      }
      // Don't handle shortcuts when typing in an input
      if (['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName) || e.target.isContentEditable) return;
      if (e.altKey || e.ctrlKey || e.metaKey || (e.code === 'Space' && e.target.tagName === 'BUTTON')) return;

      if (this.isInitialized && (e.code === 'KeyH' || (this.scene.cleanView && e.code === 'Escape'))) {
        if (!e.repeat) this.setCleanView(!this.scene.cleanView);
        return;
      }
      if (e.code === 'Space') {
        e.preventDefault();
        this.togglePlayback();
      } else if (e.code === 'ArrowLeft') {
        this.setLiveFollow(false);
        this.timeController?.seek(this.timeController.currentTime - 5);
      } else if (e.code === 'ArrowRight') {
        this.setLiveFollow(false);
        this.timeController?.seek(this.timeController.currentTime + 5);
      } else if (e.code === 'KeyM' && this.selectedShipId && !this.scene.cleanView) {
        this.hullInspector.show();
      } else if (e.code === 'KeyB' && this.isInitialized && !e.repeat) {
        this.jumpToBurn(!e.shiftKey);
      } else if (e.code === 'KeyF') {
        this.showFleetView();
      } else if (e.code === 'KeyD' && this.isInitialized) {
        this.decisions.setOpen(!this.decisions.open);
      } else if (e.code === 'KeyO' && this.isInitialized && this.approachView?.hasData()) {
        this.approachView.toggle();
      } else if (e.code === 'Escape' && this.decisions.open) {
        this.decisions.setOpen(false);
      } else if (e.code === 'KeyC') {
        this.toggleContacts();
      } else if (e.code === 'KeyL' && !e.repeat) {
        this.cycleLabelMode();
      } else if (e.code === 'KeyA' && !e.shiftKey && this.isInitialized) {
        this.toggleDirector();
      } else if (e.code === 'KeyN' && this.isInitialized) {
        this.toggleComms();
      } else if (e.code === 'KeyS' && !e.shiftKey && !e.repeat && this.scene) {
        this.cycleScaleMode();
      } else if ((e.code === 'BracketRight' || e.code === 'BracketLeft') && this.isInitialized) {
        // ] / [ : next / previous highlight (Director.highlightList)
        const t = stepHighlight(this.cameraController.highlights, this.timeController.currentTime,
          e.code === 'BracketRight' ? 1 : -1);
        if (t !== null) { this.setLiveFollow(false); this.timeController.seek(t); }
      }
    });

    // Window resize
    window.addEventListener('resize', () => this.resizeBattleView());
    // Let inputs bypass the lower refresh rate of an idle mobile view.
    this.wakeDisplay = () => { this.lastInteraction = performance.now(); };
    for (const event of ['pointerdown', 'keydown', 'click']) {
      document.addEventListener(event, this.wakeDisplay, { capture: true, passive: true });
    }
  }

  resizeBattleView() {
    if (!this.isInitialized || this.graphicsLost) return;
    this.wakeDisplay();
    const aspect = this.scene.camera.aspect;
    this.scene.onResize();
    if (this.hullInspector?.open) this.shipCutaway3D.render();
    this._frameAt = 0;
    const cam = this.cameraController;
    cam.resizeView(aspect, this.directorFrame(true));
    if (cam.fleetFramed && !cam.director.enabled && this.currentState) {
      cam.focusFleet(this.currentState.ships, this.directorFrame(true));
    }
  }

  /**
   * Load battle from file
   */
  async loadFromFile(file) {
    this.demoName = null;
    this.hideFileSelector();
    this.showLoading();
    this.setLoadingStatus('Reading file...');

    try {
      const data = await readRecordingFile(file);   // .json or .json.gz
      await this.initializeBattle(data, file.name);
    } catch (error) {
      console.error('Failed to load file:', error);
      this.teardownBattle();
      showFileSelector(error.message);
    }
  }

  /**
   * Load battle from URL
   */
  async loadFromUrl(url) {
    this.demoName = [...demos.values()].find(demo => demo.url.href === url)?.name;
    this.hideFileSelector();
    this.showLoading();
    this.setLoadingStatus('Fetching recording...');

    try {
      const data = await fetchRecording(url);   // .json or .json.gz
      this.setLoadingStatus('Parsing data...');
      await this.initializeBattle(data, url.split('/').pop());
    } catch (error) {
      console.error('Failed to load URL:', error);
      this.teardownBattle();
      showFileSelector(error.message);
    }
  }

  /**
   * Initialize battle with loaded data
   */
  async initializeBattle(data, filename) {
    const session = this.live;
    this.setLoadingStatus('Reading battle events…');
    this.setLoadingProgress(20);
    // Let the browser paint between the CPU-heavy stages on a phone.
    await this.delay(16);
    if (session !== this.live) return;

    // Parse battle data
    this.loader = new BattleLoader();
    this.loader.parse(data);
    this.setLoadingProgress(40);

    // Initialize scene
    this.setLoadingStatus('Creating tactical display…');
    this.disposeScene();   // no-op after a reset; guards any other reload path
    this.scene = new SceneManager(this.elements.canvas);
    this.scene.controls.addEventListener('change', this.wakeDisplay);
    if (this.scene.weapons?.engagements) this.scene.weapons.engagements.mode = this.contacts.mode;
    this.tracks = new Tracks(this.scene, new TrajectoryPredictor(this.loader));
    this.tracks.hud = this.trackHud;
    this.tracks.othersPathOnly = this.contacts.mode !== 'full';
    this.scene.loader = this.loader;   // hull rigs read targets, shots, launches, PD dwell
    this.syncScaleButton();
    this.setLoadingProgress(50);

    // Initialize time controller. The extra seconds are an epilogue: a ship
    // destroyed near the end still gets its full destruction sequence
    // instead of freezing mid-fireball when the recording ends. A live
    // battle has no epilogue until it actually ends: its timeline spans the
    // footage received so far up to the next checkpoint, and the playhead
    // may only run to the newest frame (available).
    const liveRunning = this.live && !this.live.ended;
    this.timeController = new TimeController(liveRunning ? this.liveTimelineSpan() : this.replayEnd(),
      { speed: this.playbackSpeed });
    if (liveRunning) this.timeController.setAvailable(this.loader.duration);
    this.timeController.onTimeChange((time, duration) => {
      this.updateTimeDisplay(time, duration);
    });
    this.setLoadingProgress(55);

    // Initialize camera controller
    this.cameraController = new CameraController(
      this.scene.camera,
      this.scene.controls,
      this.scene
    );
    this.cameraController.onDirectorChange = state => this.directorChip?.update(state);
    // Auto director on unless ?director=0 (a harness placing the camera itself)
    const directorOn = new URLSearchParams(window.location.search).get('director') !== '0';
    this.needsFleetFraming = !directorOn;

    // Create ships
    this.setLoadingStatus('Building ships…');
    await this.delay(16);
    if (session !== this.live) return;
    for (const [shipId, shipInfo] of Object.entries(this.loader.ships)) {
      this.scene.createShip(shipId, shipInfo.faction, shipInfo.type);
    }
    // Death causes + final vectors drive the two-stage destruction sequence
    this.scene.deathInfo = this.loader.buildDeathInfo();
    this.scene.damageFX?.setRecording(this.loader);
    this.cameraController.setDirectorRecording({ events: this.loader.events, deathInfo: this.scene.deathInfo,
      simTrace: this.loader.simTrace, live: !!liveRunning });
    this.cameraController.setDirector(directorOn);

    // Shaders: seconds of work on some machines, so say so and keep the page alive
    const scene = this.scene;
    await scene.compileShaders((done, total) => this.showCompiling(done, total));
    if (session !== this.live || scene !== this.scene) return;

    // Update UI
    this.updateBattleInfo();
    this.populateShipLists();
    this.decisions.reset();
    this.resetHud();
    this.setupApproachAndObjective();
    this.contacts.populate(this.loader.ships);
    document.getElementById('viewControls').classList.remove('hidden');
    this.populateTimelineMarkers();
    this.updateFleetStatus();

    // Hide loading and start
    this.isInitialized = true;
    this.mobile.resize();
    this.directorChip?.setVisible(true);
    this.hideLoading();

    // Start animation loop
    this.startAnimationLoop();

    // Live: join one checkpoint before the live edge (or at the start); a
    // battle that already ended is a replay, watched from the beginning
    if (liveRunning && this.live.phase !== 'ended') {
      this.timeController.seek(liveStartTime(this.loader.duration, this.live.interval, this.live.status));
    }

    // Deep links can open a specific decision at an observed outcome.
    const replayParams = new URLSearchParams(window.location.search);
    if (replayParams.get('hud') === '0') this.setCleanView(true);
    const startTime = Number(replayParams.get('t'));
    if (replayParams.has('t') && Number.isFinite(startTime)) this.timeController.seek(startTime);
    const initialShip = replayParams.get('ship');
    if (initialShip && this.loader.ships[initialShip]) this.selectShip(initialShip);
    if (!this.live && replayParams.get('sequence') === '1' && this.approachView?.hasData()) {
      const draft = data.provenance?.draft;
      this.timeController.pause();
      if (draft?.alpha && draft?.beta) {
        this.draftSplash.show({
          mode: 'replay', title: data.battle_name,
          alpha: normaliseDraftEntry(draft.alpha, 'alpha', data.alpha_model),
          beta: normaliseDraftEntry(draft.beta, 'beta', data.beta_model),
          onContinue: () => this.approachView.startSequence(),
          onSkip: () => this.approachView.enterBattle(),
        });
      } else {
        this.approachView.startSequence();
      }
    } else if (replayParams.get('approach') === '1' && this.approachView?.hasData()) {
      this.approachView.setOpen(true);
      this.timeController.pause();
    } else if (replayParams.get('decisions') === '1') {
      this.decisions.setOpen(true);
      const decisionId = replayParams.get('decision');
      if (decisionId && this.loader.decisions.byId.has(decisionId)) this.decisions.pin(decisionId);
      this.decisions.update(this.timeController.currentTime);
      if (this.live) this.timeController.play();
      else this.timeController.pause();
    } else if (replayParams.get('inspect') === '1' && this.selectedShipId) {
      this.hullInspector.show();
    } else if (['terminal', 'ignition'].includes(replayParams.get('burn')) &&
               this.jumpToBurn(replayParams.get('burn') === 'terminal', replayParams.get('burnFrame'))) {
      this.timeController.pause();
    } else this.timeController.play();
    this.updatePlayPauseButton();
  }

  /**
   * Replay timeline end: the recording plus a 20 s epilogue, extended until
   * the latest wreck (drift + 40 s breakup) has fully played out.
   */
  replayEnd() {
    return Math.max(this.loader.duration + 20, latestWreckEnd(this.loader.buildDeathInfo()));
  }

  /**
   * Main animation loop
   */
  startAnimationLoop() {
    watchPanels();
    let lastTimestamp, lastDraw;
    const meter = new URLSearchParams(location.search).get('perf') === '1'
      ? frameMeter(document.getElementById('frameMeter')) : null;

    const animate = (timestamp) => {
      if (this.graphicsLost || this.recompiling) {
        lastTimestamp = undefined;
        meter?.reset();
        this.animationId = requestAnimationFrame(animate);
        return;
      }
      const workStart = performance.now();
      refreshPanels(workStart);
      const elapsed = (timestamp - (lastTimestamp ?? timestamp)) / 1000;
      // A stalled tab must not fast-forward the battle. Still sample the
      // current playhead, even on a slow first frame or a manual seek.
      const deltaTime = elapsed > 1 && !this.slowFrameOk ? 0 : elapsed;
      lastTimestamp = timestamp;
      // The modal pauses the clock. Keep its 2D inspection responsive,
      // rendering the underlying WebGL scene again on a hit jump or close.
      if (this.hullInspector?.open && !this.live && !this.slowFrameOk && this.currentState &&
          !this.pendingEvidenceFocus && this.scene.currentTime === this.timeController.currentTime &&
          this.hullInspector.lastState === this.timeController.currentTime) {
        this.shipCutaway3D.spin(timestamp);
        meter?.reset();
        this.animationId = requestAnimationFrame(animate);
        return;
      }
      if (this.draftSplash?.mode === 'replay' || (this.approachView?.open && !this.slowFrameOk)) {
        meter?.reset();
        this.animationId = requestAnimationFrame(animate);
        return;
      }

      // At rest only ambient effects (exhaust, stars) still move. Limit
      // those draws on mobile, including a live wait at a checkpoint.
      // Clock advances, controls, metrics and capture runs stay responsive.
      const clock = this.timeController;
      if (this.scene.gfx.mobile && !meter && !this.slowFrameOk && (!clock.isPlaying || clock.buffering) &&
          this.currentState && this.scene.currentTime === clock.currentTime && !this.pendingEvidenceFocus &&
          timestamp - this.lastInteraction > 750 && timestamp - lastDraw < 65) {
        this.animationId = requestAnimationFrame(animate);
        return;
      }
      lastDraw = timestamp;
      if (this.isInitialized) {
        // Update time. Live follow-head tracks the newest frame instead of
        // free-running (which would auto-pause at the still-growing end).
        if (this.live?.started && this.live.follow && !this.live.ended && this.timeController.isPlaying) {
          this.updateFollowHead(deltaTime);
        } else {
          this.timeController.update(deltaTime);
        }

        // Get interpolated state (pass loader for projectile extrapolation to impact)
        const frameData = this.loader.getFrameAt(this.timeController.currentTime);
        this.currentState = Interpolator.getInterpolatedState(frameData, this.loader);

        const currentPlaybackTime = this.timeController.currentTime;
        this.decisions.update(currentPlaybackTime);
        this.scene.currentTime = currentPlaybackTime;

        // Clear before updating ships so a backwards seek can recreate a
        // wreck at its recorded age in this same frame.
        if (currentPlaybackTime < this.lastHitEventTime) {
          this.scene.clearHitEffects();
          this.lastHitEventTime = currentPlaybackTime - 6;
        }
        if (currentPlaybackTime < this.lastDestructionTime) {
          this.scene.clearDestructionEffects();
          this.lastDestructionTime = currentPlaybackTime;
        }
        if (currentPlaybackTime < this.lastMomentTime) {
          this.scene.clearSmallEffects();
          this.lastMomentTime = currentPlaybackTime - 6;
        }

        // Update ships (with radiator state from the event timeline)
        for (const [shipId, state] of Object.entries(this.currentState.ships)) {
          state.radiatorsExtended = this.loader.getRadiatorStateAt(shipId, currentPlaybackTime);
          this.scene.updateShip(shipId, state);
        }

        // Camera next: with the ships at this frame's positions, and before
        // anything that is placed on a hull. In the auto scale mode a hull's
        // draw size follows the camera (render/Scale.js), so the camera is
        // settled first and every effect of the frame - mounts, impacts,
        // jets, wrecks - sees the one scale the hull is drawn at, also on
        // the frame of a director cut.
        if (this.needsFleetFraming) {
          this.cameraController.focusFleet(this.currentState.ships, this.directorFrame(true));
          this.needsFleetFraming = false;
        }
        this.updateRelayObjectiveHud(currentPlaybackTime);
        if (this.pendingEvidenceFocus) {
          const id = this.pendingEvidenceFocus;
          this.pendingEvidenceFocus = null;
          if (this.mobile.active && this.selectedShipId !== id) {
            this.selectShip(id, { keepDecision: this.decisions.open });
          } else this.trackShip(id);
        }
        const burn = this.cameraController.burnView;
        const firstBurnFrame = burn && !burn.last;
        this.cameraController.update(this.currentState.ships,
          { time: currentPlaybackTime, dt: deltaTime, torpedoes: this.currentState.torpedoes, ...this.directorFrame() });

        this.scene.syncCamera();
        // On the first cut, a formerly magnified launcher has just shrunk
        // to true scale. Settle the camera on its newly drawn rack.
        if (firstBurnFrame && this.cameraController.burnView && this.cameraController.trackBurn()) {
          this.scene.syncCamera();
        }

        // RCS attitude jets, fired from the recorded rotation around this time
        this.scene.rcs.update(this.scene.ships, this.loader.simTrace, currentPlaybackTime);

        // Slugs, torpedoes, PD beams, muzzle discharge and the instant
        // impact flash: stateless, evaluated from the recording each frame
        // (engagement lines: the selected or hovered ship's are drawn at full weight)
        if (this.scene.weapons.engagements) this.scene.weapons.engagements.focusId = this.selectedShipId || this.contacts.hoverId;
        this.scene.weapons.update(this.loader, currentPlaybackTime);
        this.updateBurnButton();

        // Torpedo lifecycle moments crossing this frame: detonations,
        // misses, seeker kills, burnouts - plus gun muzzle flashes
        const momentStart = Math.max(this.lastMomentTime, currentPlaybackTime - 6);
        const moments = this.loader.getTorpedoMomentsInRange(momentStart, currentPlaybackTime);
        for (const m of moments) {
          if (m.kind === 'impact') {
            this.scene.spawnTorpedoDetonation(m.position, m.data.damageGj || 8, m.timestamp);
          } else if (!this.scene.weapons.ownsMoment(m.kind)) {
            this.scene.spawnSmallEffect(m.position, m.timestamp, m.kind);
          }
        }
        this.lastMomentTime = currentPlaybackTime;

        // Animate small effects
        this.scene.updateSmallEffects(currentPlaybackTime);

        // Spawn hit effects when projectiles visually reach their targets
        // (based on extrapolated travel time, not recording event timestamps)
        if (!this.scene.damageFX.ownsImpacts()) {
          const since = Math.max(this.lastHitEventTime, currentPlaybackTime - 6);
          for (const impact of this.loader.getVisualImpacts(since, currentPlaybackTime)) {
            this.scene.spawnHitEffect(impact.impact_position, impact.kinetic_energy_gj, impact.timestamp);
          }
        }
        this.lastHitEventTime = currentPlaybackTime;

        // Update hit effect animations
        this.scene.updateHitEffects(currentPlaybackTime);

        // Update destruction effect animations
        this.scene.updateDestructionEffects(currentPlaybackTime);
        if (this.scene.destructionEffects.length > 0 || this.scene.destroyedShips.size > 0) {
          this.lastDestructionTime = currentPlaybackTime;
        }

        // Predicted (and in replay, actual) tracks to the next checkpoint.
        // Past the last frame (epilogue, finished live battle) there is no
        // next checkpoint: no tracks, no stale countdown.
        const trackMode = this.scene.cleanView ? 'off' : this.trackControl.effectiveMode();
        this.tracks.frame(currentPlaybackTime, this.currentState.ships,
          currentPlaybackTime > this.loader.duration + 0.5 ? 'off' : trackMode,
          this.selectedShipId || this.cameraController.targetShipId);

        // The inspector reparents the cutaway outside the telemetry drawer.
        // These views read the current replay time, so reopening or seeking
        // needs no catch-up work for frames spent hidden.
        const telemetryVisible = this.hullInspector.open ||
          (!this.scene.cleanView && (!this.mobile.active || this.mobile.panel === 'info'));
        if (telemetryVisible && this.selectedShipId && this.currentState.ships[this.selectedShipId]) {
          this.updateShipTelemetry(this.currentState.ships[this.selectedShipId]);
        }

        // Update fleet status
        this.updateFleetStatus();

        // Process events
        this.processEvents();
      }

      // Render, with the blast shake on the camera for this draw only
      // (battle time, Director.shakeAt): nothing that places the camera
      // between frames ever sees the offset
      if (this.scene.shadersStale && this.isInitialized) {
        this.recompileShaders();
        this.animationId = requestAnimationFrame(animate);
        return;
      }
      const shaking = this.isInitialized && this.currentState;
      if (shaking) this.cameraController.applyShake(this.currentState.ships, this.timeController.currentTime);
      this.scene.render();
      if (shaking) this.cameraController.removeShake();
      meter?.frame(timestamp);
      if (this.isInitialized && !this.scene.cleanView) {
        const inbound = this.contacts.update(this.scene, this.currentState?.ships, this.selectedShipId);
        this.offscreen?.update(this.scene, this.currentState?.ships, this.loader.ships, this.selectedShipId, inbound);
        if (this.mobile.active && this.selectedShipId) {
          this.mobile.updateFocus(this.currentState?.ships[this.selectedShipId], this.scene.currentTime, inbound);
        }
        this.directorChip?.update(this.cameraController.directorState());
      }
      // Trade resolution for frame rate (render/FrameGovernor.js). Only
      // back-to-back frames of a running replay say anything about speed.
      if (!this.slowFrameOk && this.isInitialized && clock.isPlaying && !clock.buffering && !this.scene.gfx.software &&
          this.scene.gfx.measure(elapsed * 1000, performance.now() - workStart)) this.scene.onResize();

      this.animationId = requestAnimationFrame(animate);
    };

    this.animationId = requestAnimationFrame(animate);
  }

  // ==================== Live mode ====================
  //
  // A live battle streams in bursts: one decision interval of footage in a
  // few seconds, then nothing while the commanders deliberate. The viewer
  // plays it like a broadcast with a short delay (LiveSession.paceLiveHead),
  // shows who the battle is waiting for at each checkpoint, survives server
  // restarts (battle_id) and crashes (backoff, connection-lost card, saved
  // replay), and closes with a verdict card once the footage has played out.

  /** Live overlays: draft splash, deliberation / connection / end cards, auto-cam chip, off-screen chevrons. */
  initLiveUi() {
    this.draftSplash = new DraftSplash({ onDismiss: () => this.dismissDraftSplash() });
    this.deliberationCard = new DeliberationCard();
    this.connectionCard = new ConnectionCard({
      onReplay: () => this.loadSavedReplay(),
      onRetry: () => this.retryLiveNow(),
      onStop: () => this.endLiveHere(),
    });
    this.endCard = new EndCard({
      onSeek: t => this.watchFrom(t),
      onReplay: () => this.watchFrom(0),
      onDecisions: () => this.decisions.setOpen(true),
    });
    this.directorChip = new DirectorChip({ onToggle: () => this.toggleDirector() });
    this.directorChip.setVisible(false);
    this.offscreen = new OffscreenIndicators({
      onFleet: faction => this.frameFaction(faction),
      onShip: id => this.selectShip(id),
    });
    document.getElementById('livePaceBtn')?.addEventListener('click', () => {
      if (this.live) this.setLivePace(this.live.pace === 'edge' ? 'realtime' : 'edge');
    });
    document.getElementById('liveFleetsBtn')?.addEventListener('click', () => this.showDraftRecap());
    this.elements.liveStatusText?.addEventListener('click', () => {
      if (this.live?.ended && this.live.endShown) this.showEndCard();
      else if (this.mobile.active) this.mobile.show(this.mobile.panel === 'view' ? '' : 'view');
    });
  }

  /**
   * Where the auto director and the fleet view put the action: centred (NDC
   * x `shift`) in the view left free by the registry and the right-hand
   * columns (telemetry, decisions, command net), filling a matching share
   * of the width (ViewInsets.js). Re-measured at most twice a second;
   * `fresh` re-measures now (a panel was just toggled).
   */
  directorFrame(fresh = false) {
    const now = performance.now();
    if (!fresh && this._frameAt && now - this._frameAt < 500) return this._frame;
    this._frameAt = now;
    const width = this.scene.viewport.width;
    const insets = this.mobile.active ? { left: 0, right: 0 } : viewInsets(document, width);
    this._frame = freeViewFrame(width, insets);
    // Orbit controls keep their subject at the screen centre, so the
    // larger column limits how far its silhouette may extend either way.
    this._frame.orbitWidth = Math.max(.32, 1 - 2 * Math.max(insets.left, insets.right) / width);
    if (this.mobile.active && this.scene.viewport.height > width) this._frame.widthShare = 0.88;
    return this._frame;
  }

  /** A: arm the auto director (or switch it off when it is already flying). */
  toggleDirector() {
    const cam = this.cameraController;
    if (!cam) return;
    const on = !(cam.director.enabled && !cam.director.hold);
    if (on && this.selectedShipId) this.deselectShip();   // the director flies the free camera
    cam.setDirector(on);
  }

  /** Off-screen chevron click: frame that fleet (re-arms a held director). */
  frameFaction(faction) {
    const cam = this.cameraController;
    if (!cam || !this.currentState) return;
    if (this.selectedShipId) this.deselectShip();
    if (cam.director.enabled) {
      cam.focusFleet(this.currentState.ships, this.directorFrame(true));
      return;
    }
    const ships = Object.fromEntries(Object.entries(this.currentState.ships)
      .filter(([id]) => (this.loader.ships[id]?.faction || id.split('_')[0]) === faction));
    cam.focusFleet(ships, this.directorFrame(true));
  }

  /** End card / kill list: play from t (leaves the live head). */
  watchFrom(t) {
    if (!this.timeController) return;
    this.setLiveFollow(false);
    this.timeController.seek(t);
    this.timeController.play();
    this.updatePlayPauseButton();
  }

  /**
   * Enter live mode: poll the battle server, stream frames into the
   * loader, and keep playback tracking the live head.
   * @param {string} base - Base URL of the live API (default '/live')
   * @param {Object} [opts] - {banner}: HUD notice, e.g. after a battle switch
   */
  startLiveMode(base, { banner = null } = {}) {
    const now = performance.now();
    this.live = {
      base: base,
      clientId: newLiveClientId(),   // names this viewer to the server's end-of-battle linger
      battleId: null,
      phase: null,
      status: null,
      prevStatus: null,
      statusSince: now,
      checkpoint: 0,
      simTimeS: 0,
      nextCheckpointT: 0,
      interval: 30,
      waitingFor: [],
      draft: null,
      stage: null,
      error: null,
      pendingCalls: [],
      statusAge: null,
      receivedAt: now,
      spend: null,
      models: null,
      replayUrl: null,
      result: null,
      provenance: null,
      follow: true,
      pace: 'realtime',   // 'realtime' (broadcast delay) | 'edge' (hug the newest frame)
      paceState: 'playing',
      showPaths: this.trackControl.mode !== 'off',
      lastFrameT: 0,
      started: false, // battle data received and scene initialized
      ended: false,
      endShown: false,
      verdict: null,
      connected: false,
      everConnected: false,
      failures: 0,
      lost: false,
      stopped: false,
      lastOkAt: now,
      nextPollAt: now,
      timer: null,
      uiTimer: null,
      polling: false,
      sawDraft: false,
      splashUntil: 0,
      recapOpen: false,
      banner,
      bannerUntil: banner ? now + 8000 : 0,
    };
    this.hideFileSelector();
    this.mobile.resize();
    this.elements.liveHud.classList.remove('hidden');
    // HUD clocks (deliberation timer, delay, retry countdown) tick between polls
    this.live.uiTimer = setInterval(() => this.updateLiveHud(), 500);
    this.updateLiveHud();
    this.pollLive();
  }

  /** A different battle is on the wire: tear this one down and follow the new one. */
  restartLiveMode(banner) {
    const base = this.live?.base || '/live';
    this.teardownBattle();
    this.startLiveMode(base, { banner });
  }

  /**
   * One poll cycle. Reschedules itself: every 2 s while the server answers,
   * backing off 2 -> 4 -> 8 -> 15 s while it does not. After
   * LOST_AFTER_FAILURES misses the connection-lost card offers the saved
   * replay; retries continue in the background.
   */
  async pollLive() {
    const live = this.live;
    if (!live || live.ended || live.polling || live.stopped) return;
    live.polling = true;
    if (live.timer) { clearTimeout(live.timer); live.timer = null; }
    let ok = false;
    try {
      const query = recordingQuery({ clientId: live.clientId, started: live.started,
        lastFrameT: live.lastFrameT, lastSeq: this.loader?.lastEventSequence });
      const response = await fetch(`${live.base}/recording${query}`, { cache: 'no-store' });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const payload = await response.json();
      if (this.live !== live) return;   // torn down or switched battles meanwhile
      ok = true;
      live.connected = live.everConnected = true;
      live.failures = 0;
      live.lost = false;
      live.lastOkAt = performance.now();
      await this.handleLivePayload(payload);
    } catch (error) {
      if (this.live !== live) return;
      console.warn('Live poll failed:', error);
      live.connected = false;
      live.failures++;
      if (live.everConnected && live.failures >= LOST_AFTER_FAILURES) live.lost = true;
    } finally {
      if (this.live === live) live.polling = false;
    }
    if (this.live !== live || live.ended || live.stopped) return;
    // Before the first answer the server is probably still starting: keep it brisk
    const delay = ok ? 2 : backoffDelay(live.everConnected ? live.failures : Math.min(live.failures, 2));
    live.nextPollAt = performance.now() + delay * 1000;
    live.timer = setTimeout(() => this.pollLive(), delay * 1000);
    this.updateLiveHud();
  }

  retryLiveNow() {
    const live = this.live;
    if (!live || live.ended) return;
    live.stopped = false;
    this.pollLive();
  }

  async handleLivePayload(payload) {
    const live = this.live;
    const info = payload.live || {};
    const reason = newBattleReason(
      { battleId: live.battleId, started: live.started, lastFrameT: live.lastFrameT, interval: live.interval }, info);
    if (reason) {
      console.info(`Live: a new battle is on the wire (${reason}); switching`);
      this.restartLiveMode('NEW BATTLE DETECTED');
      return;
    }
    live.battleId = info.battle_id || live.battleId;
    live.phase = info.phase;
    live.status = info.status;
    if (live.status !== live.prevStatus) {
      live.prevStatus = live.status;
      live.statusSince = performance.now();
    }
    live.checkpoint = info.checkpoint ?? 0;
    live.simTimeS = info.sim_time_s ?? 0;
    live.nextCheckpointT = info.next_checkpoint_t ?? 0;
    live.interval = info.decision_interval_s || live.interval || 30;
    live.firstCheckpointT = Number.isFinite(info.first_checkpoint_t) ? info.first_checkpoint_t : live.interval;
    live.waitingFor = info.waiting_for || [];
    live.draft = info.draft || live.draft;
    live.stage = info.stage ?? null;
    live.error = info.error ?? null;
    live.pendingCalls = info.pending_calls || [];
    live.statusAge = typeof info.status_age_s === 'number' ? info.status_age_s : null;
    live.receivedAt = performance.now();
    live.spend = info.spend ?? live.spend;
    live.models = info.models || live.models;
    live.replayUrl = info.replay_url ?? live.replayUrl;
    live.result = info.result ?? live.result;
    if (info.phase === 'draft') live.sawDraft = true;

    const recording = payload.recording;
    if (recording?.provenance) live.provenance = recording.provenance;
    if (!live.started) {
      // recording stays null through the draft phase; wait for frames so
      // the interpolator always has something to bracket
      if (recording && (recording.sim_trace || []).length > 0) {
        await this.initializeBattle(recording, 'LIVE');
        if (this.live !== live) return;
        live.started = true;
        live.lastFrameT = this.loader.duration;
        // Coming from the draft: keep the committed fleets (and both
        // admirals' reasoning, now unsealed) up while the fleets close
        if (live.sawDraft) live.splashUntil = performance.now() + 14000;
      }
    } else if (recording) {
      this.applyLiveChunk(recording);
    }

    if (info.phase === 'ended' && !live.ended) {
      await this.finishLiveBattle();
    }

    this.updateLiveHud();
  }

  /**
   * Merge one poll's recording chunk. Deliberation-only polls (orders,
   * model calls) skip the death / damage / director rebuilds.
   */
  applyLiveChunk(recording) {
    const loader = this.loader;
    const frames = loader.simTrace.length;
    if (!loader.appendLiveData(recording)) {
      this.updateLiveTimeline();
      return false;
    }
    this.live.lastFrameT = loader.duration;
    const commandLayer = /^(model_|admiral_|captain_|comms_|command_status|decision_point|message$)/;
    const combat = loader.simTrace.length > frames ||
      (recording.events || []).some(e => !commandLayer.test(e.event_type || ''));
    if (combat) {
      this.scene.deathInfo = loader.buildDeathInfo();
      this.scene.damageFX?.setRecording(loader);
      this.cameraController.setDirectorRecording({ events: loader.events, deathInfo: this.scene.deathInfo,
        simTrace: loader.simTrace, live: !this.live?.ended });
    }
    this.updateLiveTimeline();
    this.updateBattleInfo();
    this.populateTimelineMarkers();
    return true;
  }

  /**
   * Live timeline: the bar spans the footage received plus the run up to the
   * next checkpoint (so its marker sits at its true place); the playhead may
   * only reach the newest frame.
   */
  liveTimelineSpan() {
    const live = this.live;
    const available = this.loader?.duration || 0;
    return Math.max(available, nextCheckpointAfter(Math.max(live?.simTimeS || 0, available), live?.interval || 30)) + 5;
  }

  updateLiveTimeline() {
    const tc = this.timeController;
    if (!tc || !this.live || this.live.ended) return;
    tc.setAvailable(this.loader.duration);
    tc.setDuration(this.liveTimelineSpan());
    this.updateBufferMask();
  }

  /** Hatched span of the timeline whose footage has not arrived yet. */
  updateBufferMask() {
    let mask = document.getElementById('liveBufferMask');
    const track = document.querySelector('#playbackControls .timeline-track');
    if (!mask && track) {
      mask = document.createElement('div');
      mask.id = 'liveBufferMask';
      mask.className = 'live-buffer-mask';
      mask.title = 'Not received yet';
      track.appendChild(mask);
    }
    if (!mask) return;
    const tc = this.timeController;
    const show = !!(this.live?.started && !this.live.ended && tc && tc.available < tc.duration);
    mask.hidden = !show;
    if (show) mask.style.left = `${(tc.available / tc.duration) * 100}%`;
  }

  /**
   * Battle over: one more incremental fetch as a safety net (the server
   * lingers for it), then hand back to normal replay. The 'ended' poll
   * itself already carried the verdict, so a failed fetch loses nothing.
   */
  async finishLiveBattle({ fetchFinal = true } = {}) {
    const live = this.live;
    if (live.timer) {
      clearTimeout(live.timer);
      live.timer = null;
    }
    if (fetchFinal && live.started && !live.lost) {
      try {
        const query = recordingQuery({ clientId: live.clientId, started: true,
          lastFrameT: live.lastFrameT, lastSeq: this.loader.lastEventSequence });
        const response = await fetch(`${live.base}/recording${query}`, { cache: 'no-store' });
        if (response.ok && this.live === live) {
          const payload = await response.json();
          if (payload.recording?.provenance) live.provenance = payload.recording.provenance;
          if (payload.recording) this.applyLiveChunk(payload.recording);
          live.result = payload.live?.result ?? live.result;
        }
      } catch (error) {
        console.warn('Final live fetch failed (keeping what was received):', error);
      }
    }
    if (this.live !== live) return;
    live.ended = true;
    // The battle is a replay now: the director may look ahead
    this.cameraController?.setDirectorRecording({ events: this.loader.events, deathInfo: this.scene.deathInfo,
      simTrace: this.loader.simTrace, live: false });
    live.lost = false;
    live.recapOpen = false;
    this.connectionCard.hide();
    this.deliberationCard.hide();
    if (live.started) {
      live.lastFrameT = this.loader.duration;
      // Restore the destruction epilogue for the completed replay
      this.timeController.setAvailable(Infinity);
      this.timeController.setDuration(this.replayEnd());
      this.updateBufferMask();
      this.updateBattleInfo();
      this.populateTimelineMarkers();
      this.scene.updatePredictedPaths?.(null);
      if (live.follow) {
        this.timeController.play();   // play out the delayed footage at the chosen speed
        this.updatePlayPauseButton();
      }
    }
    live.verdict = this.computeVerdict();
    this.updateLiveHud();
  }

  computeVerdict() {
    const live = this.live;
    const meta = this.loader?.metadata || {};
    return classifyVerdict({
      winner: (live.started ? meta.winner : null) ?? live.result?.winner ?? null,
      reason: (live.started ? meta.resultReason : null) ?? live.result?.reason ?? live.error ?? null,
      events: live.started ? this.loader.events : [],
      billing: live.provenance?.billing || null,
      lost: !!live.endedLost,
    });
  }

  /** Server gone: load its saved replay (written every checkpoint) and finish from it. */
  async loadSavedReplay() {
    const live = this.live;
    if (!live?.replayUrl || live.replayLoading) return;
    live.replayLoading = true;
    this.updateLiveHud();
    try {
      const data = await fetchRecording(live.replayUrl, { cache: 'no-store' });
      if (this.live !== live) return;
      const savedId = data.provenance?.battle_id;
      if (savedId && live.battleId && savedId !== live.battleId) {
        console.warn(`Saved replay ${live.replayUrl} is battle ${savedId}, not ${live.battleId}`);
      }
      live.stopped = true;
      if (live.timer) { clearTimeout(live.timer); live.timer = null; }
      if (data.provenance) live.provenance = data.provenance;
      if (!live.started) {
        if ((data.sim_trace || []).length) {
          await this.initializeBattle(data, 'LIVE');
          if (this.live !== live) return;
          live.started = true;
        }
      } else {
        this.applyLiveChunk(data);
      }
      live.result = { winner: data.winner ?? null, reason: data.result_reason ?? null };
      live.endedLost = !data.winner && !data.result_reason;
      live.lost = true;   // no final fetch from a dead server
      await this.finishLiveBattle({ fetchFinal: false });
    } catch (error) {
      console.warn('Saved replay failed:', error);
      live.replayError = `Saved replay unavailable (${error.message || error})`;
    } finally {
      if (this.live === live) {
        live.replayLoading = false;
        this.updateLiveHud();
      }
    }
  }

  /** Stop polling and treat what was received as the whole battle. */
  async endLiveHere() {
    const live = this.live;
    if (!live || live.ended) return;
    live.stopped = true;
    live.endedLost = true;
    live.lost = true;
    await this.finishLiveBattle({ fetchFinal: false });
  }

  /**
   * Advance the live head (broadcast delay, see LiveSession.paceLiveHead).
   * Speed buttons set the rate; it only speeds up past maxLag behind.
   */
  updateFollowHead(deltaTime) {
    const tc = this.timeController;
    const live = this.live;
    const step = paceLiveHead({
      current: tc.currentTime, available: this.loader.duration, dt: deltaTime,
      speed: tc.playbackSpeed, status: live.status, pace: live.pace, maxLag: defaultMaxLag(live.interval),
    });
    live.paceState = step.state;
    if (step.time !== tc.currentTime) {
      tc.currentTime = step.time;
      tc.notifyCallbacks();
    }
  }

  setLiveFollow(on) {
    if (!this.live || this.live.follow === on) return;
    this.live.follow = on;
    if (on && this.timeController && !this.live.ended && this.loader) {
      const tc = this.timeController;
      // Rejoin the broadcast; from far back, start at the last interval
      if (this.loader.duration - tc.currentTime > defaultMaxLag(this.live.interval)) {
        tc.seek(Math.max(0, this.loader.duration - this.live.interval));
      }
      tc.play();
      this.updatePlayPauseButton();
    }
    this.updateLiveHud();
  }

  setLivePace(pace) {
    if (!this.live) return;
    this.live.pace = pace === 'edge' ? 'edge' : 'realtime';
    if (!this.live.follow) this.setLiveFollow(true);
    this.updateLiveHud();
  }

  setLivePaths(on) {
    if (!this.live) return;
    // Same tracks as replay (TrajectoryPredictor over the streamed frames)
    this.trackControl.set(on ? 'predicted' : 'off');
  }

  /** Wall seconds in the server's current status (deliberation timer). */
  liveStatusElapsed() {
    const live = this.live;
    const now = performance.now();
    if (live.statusAge != null) return live.statusAge + (now - live.receivedAt) / 1000;
    return (now - live.statusSince) / 1000;
  }

  /**
   * The live HUD and overlays. Runs on every poll and twice a second
   * (clocks); every element writes the DOM only when its text changes.
   */
  updateLiveHud() {
    const live = this.live;
    if (!live) return;
    const now = performance.now();
    const tc = this.timeController;
    const current = live.started && tc ? tc.currentTime : 0;
    const available = live.started ? this.loader.duration : 0;
    const atEdge = live.started && !live.ended && available - current < 2.5;
    const deciding = live.connected && live.status === 'paused' && live.started && !live.ended;
    const elapsed = this.liveStatusElapsed();

    let text;
    let dot;
    if (live.ended) {
      const footageLeft = live.started ? this.loader.duration - current : 0;
      if (live.endShown || !live.started || footageLeft <= 0.5) {
        const v = live.verdict || this.computeVerdict();
        text = `${v.title}${v.detail ? ` — ${v.detail}` : ''}`;
      } else {
        text = `BATTLE OVER · ${formatClock(footageLeft)} OF FOOTAGE TO PLAY`;
      }
      dot = 'ended';
    } else if (live.lost) {
      text = 'CONNECTION LOST · battle server not responding';
      dot = 'lost';
    } else if (!live.connected) {
      const wait = Math.max(0, Math.ceil((live.nextPollAt - now) / 1000));
      text = live.everConnected
        ? `RECONNECTING · ${live.failures} missed · retry in ${wait}s`
        : `CONNECTING…${live.failures ? ` retry in ${wait}s` : ''}`;
      dot = 'wait';
    } else if (!live.started) {
      text = live.phase === 'draft' ? this.formatDraftStatus(live.draft)
        : `WAITING FOR THE BATTLE${live.stage ? ` · ${live.stage}` : ''}`;
      dot = 'deciding';
    } else if (deciding && atEdge) {
      text = `CP${live.checkpoint} · ${this.mobile.active ? '' : 'COMMANDERS '}DECIDING ${formatClock(elapsed)}`;
      dot = 'deciding';
    } else {
      text = `LIVE · T+${Math.round(current)}s`;
      if (live.status === 'paused') text += ` · CP${live.checkpoint} DECIDING ${formatClock(elapsed)}`;
      if (!live.follow) text += ' · REVIEWING';
      dot = 'live';
    }
    if (live.bannerUntil > now) text = `${live.banner} · ${text}`;
    if (this.elements.liveStatusText.textContent !== text) this.elements.liveStatusText.textContent = text;
    const showResult = live.ended && live.endShown;
    this.elements.liveStatusText.disabled = !(showResult || this.mobile.active);
    this.elements.liveStatusText.title = showResult ? 'Show battle results' : this.mobile.active ? 'Live controls' : '';
    const dotClass = `live-dot ${dot}${dot === 'live' ? ' active' : ''}`;
    if (this.elements.liveDot.className !== dotClass) this.elements.liveDot.className = dotClass;

    // Delay chip: how far the playhead runs behind the battle server
    const delayEl = document.getElementById('liveDelay');
    if (delayEl) {
      const show = live.started && !live.ended && live.connected;
      delayEl.classList.toggle('hidden', !show);
      if (show) {
        const delay = liveDelay(Math.max(live.simTimeS, available), current);
        const label = this.mobile.active ? (delay < 2.5 ? 'LIVE EDGE' : `−${Math.round(delay)}s`)
          : !live.follow ? `−${Math.round(delay)}s · PAUSED HEAD`
          : live.paceState === 'catching-up' ? `⏩ −${Math.round(delay)}s`
            : delay < 2.5 ? 'AT LIVE EDGE' : `DELAY −${Math.round(delay)}s`;
        if (delayEl.textContent !== label) delayEl.textContent = label;
        delayEl.classList.toggle('catching', live.paceState === 'catching-up');
      }
    }
    const paceBtn = document.getElementById('livePaceBtn');
    if (paceBtn) {
      const label = live.pace === 'edge' ? 'LIVE EDGE' : 'REALTIME';
      if (paceBtn.textContent !== label) paceBtn.textContent = label;
      paceBtn.classList.toggle('active', live.follow);
      paceBtn.style.display = live.started && !live.ended ? '' : 'none';
    }
    const fleetsBtn = document.getElementById('liveFleetsBtn');
    if (fleetsBtn) fleetsBtn.style.display = live.started && live.provenance?.draft ? '' : 'none';

    this.elements.liveFollowBtn.classList.toggle('active', live.follow);
    this.elements.livePathsBtn.classList.toggle('active', live.showPaths);
    const togglesHidden = live.ended || !live.started;
    this.elements.liveFollowBtn.style.display = togglesHidden ? 'none' : '';
    this.elements.livePathsBtn.style.display = togglesHidden ? 'none' : '';

    // Deliberation card at the live edge; a compact HUD suffix otherwise
    if (deciding && atEdge && live.connected) this.deliberationCard.show(this.deliberationView(elapsed));
    else this.deliberationCard.hide();

    if (live.lost && !live.ended) {
      this.connectionCard.show({
        failures: live.failures,
        nextRetryS: live.stopped ? null : Math.max(0, (live.nextPollAt - now) / 1000),
        lastGoodS: (now - live.lastOkAt) / 1000,
        replayUrl: live.replayUrl,
        loading: live.replayLoading,
        message: live.replayError || null,
      });
    } else {
      this.connectionCard.hide();
    }

    this.updateDraftSplash(now);

    // Verdict card once the delayed footage has played out (no spoilers)
    if (live.ended && !live.endShown && (!live.started || current >= this.loader.duration + 2)) {
      live.endShown = true;
      this.showEndCard();
    }
    this.updateCheckpointMarker();
  }

  /** Data for the deliberation card at checkpoint live.simTimeS. */
  deliberationView(elapsed) {
    const live = this.live;
    const cpT = live.simTimeS || this.loader.duration;
    const alive = { alpha: 0, beta: 0 };
    for (const [id, s] of Object.entries(this.loader.simTrace.at(-1)?.ships || {})) {
      if (s.destroyed || s.dying || s.surrendered) continue;
      const f = this.loader.ships[id]?.faction || id.split('_')[0];
      if (f in alive) alive[f]++;
    }
    const progress = deliberationProgress({
      events: this.loader.getEventsInRange(cpT - 1e-3, cpT + 1e-3), ships: this.loader.ships,
      checkpointT: cpT, alive, pending: live.pendingCalls,
    });
    const waiting = !live.pendingCalls.length && live.waitingFor.length
      ? `Waiting for ${live.waitingFor.join(', ')}` : null;
    return {
      checkpoint: live.checkpoint, checkpointT: cpT, elapsed, progress, models: live.models,
      spend: live.spend, stage: live.stage, error: live.error || waiting,
      shipName: id => this.loader.ships[id]?.name || id,
    };
  }

  formatDraftStatus(draft) {
    if (!draft) return 'FLEET DRAFT';
    const parts = [];
    for (const [faction, d] of Object.entries(draft)) {
      if (!d) continue;
      parts.push(`${faction.toUpperCase()} ${d.ready ? 'READY' : d.is_mcp ? 'MCP PICKING' : 'PICKING'}`);
    }
    return `FLEET DRAFT · ${parts.join(' · ')}`;
  }

  /** Draft splash while drafting, briefly at battle start, and when reopened (FLEETS). */
  updateDraftSplash(now) {
    const live = this.live;
    let mode = null;
    if (!live.started && live.phase === 'draft') mode = 'draft';
    else if (live.recapOpen) mode = 'recap';
    else if (live.started && live.splashUntil > now && !live.ended) mode = 'starting';
    if (!mode) {
      if (this.draftSplash.visible) this.draftSplash.hide();
      return;
    }
    const summary = live.provenance?.draft;
    const pick = f => (mode !== 'draft' && summary?.[f])
      ? normaliseDraftEntry(summary[f], f, live.models?.[f])
      : normaliseDraftEntry(live.draft?.[f], f, live.models?.[f]);
    const pending = {};
    for (const call of live.pendingCalls || []) {
      if (call.faction && pending[call.faction] == null) pending[call.faction] = call.age_s + (now - live.receivedAt) / 1000;
    }
    const elapsed = live.draft?.alpha?.elapsed_s ?? live.draft?.beta?.elapsed_s;
    this.draftSplash.show({
      mode, alpha: pick('alpha'), beta: pick('beta'), pending,
      elapsed: elapsed != null ? elapsed + (now - live.receivedAt) / 1000 : this.liveStatusElapsed(),
    });
  }

  dismissDraftSplash() {
    if (!this.live) return;
    this.live.splashUntil = 0;
    this.live.recapOpen = false;
  }

  showDraftRecap() {
    if (!this.live?.provenance?.draft) return;
    this.live.recapOpen = true;
    this.updateLiveHud();
  }

  showEndCard() {
    if (!this.live) return;
    this.endCard.show(this.buildEndSummary());
  }

  /** Verdict, kills, survivors and spend for the end card. */
  buildEndSummary() {
    const live = this.live;
    let verdict = live.verdict || this.computeVerdict();
    // A battle that ended because a side could no longer deal damage says so in words (as the replay banner does)
    // (same wording as the replay banner, including a fleet whose last ships surrendered or cannot fight)
    const cause = endCause({ winner: verdict?.kind === 'victory' ? verdict.faction : null, reason: verdict?.detail }, this.lastSides);
    if (cause) verdict = { ...verdict, detail: `${cause.headline} · ${cause.detail}${cause.note ? `, ${cause.note}` : ''}${cause.inferred && verdict.detail ? ` (${verdict.detail})` : ''}` };
    const spend = live.spend;
    const billing = live.provenance?.billing || (spend ? {
      reported_cost_usd: spend.reported_usd, spend_limit_usd: spend.limit_usd, calls: spend.calls,
      failures: spend.failures, mode: spend.mode } : null);
    const summary = { verdict, duration: live.simTimeS, checkpoints: live.checkpoint, kills: [],
      survivors: { alpha: [], beta: [] }, fleetSize: { alpha: 0, beta: 0 }, billing, models: live.models };
    if (!live.started || !this.loader) return summary;
    const loader = this.loader;
    const name = id => loader.ships[id]?.name || id;
    const deaths = this.scene?.deathInfo || loader.buildDeathInfo();
    const first = new Map();
    for (const e of loader.events) {
      if ((e.event_type === 'ship_dying' || e.event_type === 'ship_destroyed') && e.ship_id && !first.has(e.ship_id)) {
        first.set(e.ship_id, { t: e.timestamp, killer: e.data?.killer_id });
      }
    }
    for (const id of new Set([...first.keys(), ...Object.keys(deaths)])) {
      const info = loader.ships[id] || {};
      const k = first.get(id);
      summary.kills.push({ t: k?.t ?? deaths[id].time, name: name(id), type: info.type,
        faction: info.faction || id.split('_')[0], killer: k?.killer ? name(k.killer) : null });
    }
    summary.kills.sort((a, b) => a.t - b.t);
    const last = loader.simTrace.at(-1)?.ships || {};
    for (const [id, info] of Object.entries(loader.ships)) {
      const f = info.faction;
      if (!(f in summary.fleetSize)) continue;
      summary.fleetSize[f]++;
      const s = last[id];
      if (s && !s.destroyed && !s.dying) summary.survivors[f].push({ name: name(id), type: info.type, hull: s.hull ?? 100 });
    }
    summary.duration = loader.duration;
    summary.checkpoints = live.checkpoint || loader.sourceData?.total_checkpoints || 0;
    return summary;
  }

  /**
   * Gold tick on the timeline at the playhead's next checkpoint (or the one
   * being decided), labelled with the time to go / deliberation clock.
   */
  updateCheckpointMarker() {
    const el = this.elements.checkpointMarker;
    if (!el) return;
    const live = this.live;
    const tc = this.timeController;
    if (!live?.started || live.ended || !tc?.duration) {
      el.classList.add('hidden');
      return;
    }
    const t = tc.currentTime;
    const deciding = live.status === 'paused' && this.loader.duration - t < 2.5;
    const cpT = deciding ? live.simTimeS : nextCheckpointAfter(t, live.interval);
    const n = deciding ? live.checkpoint : checkpointNumber(cpT, live.interval, live.firstCheckpointT);
    const label = deciding ? `CP${n} · DECIDING ${formatClock(this.liveStatusElapsed())}` : `CP${n} · ${formatClock(cpT - t)}`;
    el.style.left = `${Math.min(100, (cpT / tc.duration) * 100)}%`;
    el.title = `Checkpoint ${n} at T+${Math.round(cpT)}s`;
    if (this.elements.checkpointLabel.textContent !== label) this.elements.checkpointLabel.textContent = label;
    el.classList.toggle('deciding', deciding);
    el.classList.remove('hidden');
  }

  hideLiveOverlays() {
    this.draftSplash?.hide();
    this.deliberationCard?.hide();
    this.connectionCard?.hide();
    this.endCard?.hide();
    this.directorChip?.setVisible(false);
    this.offscreen?.clear();
    const mask = document.getElementById('liveBufferMask');
    if (mask) mask.hidden = true;
  }

  /**
   * Update battle info in header
   */
  updateBattleInfo() {
    const title = this.loader.metadata.battleName;
    const short = this.demoName && (title === 'Battle' || title?.length > 40);
    this.elements.battleName.textContent = short ? this.demoName : title || 'FLEET ENGAGEMENT';
    fitBattleTitle(this.elements.battleName, this.elements.battleName.textContent);   // one line + tooltip
    this.elements.totalTime.textContent = this.formatTime(this.loader.duration);
  }

  /**
   * Populate ship lists in registry panel
   */
  populateShipLists() {
    this.registry.populate(this.loader.ships);
  }

  /**
   * Drop colored markers on the timeline for key battle moments
   */
  populateTimelineMarkers() {
    if (!this.loader?.duration || !this.timeController) return;
    this.timelineMarkers.build(this.loader.hud, this.timeController.duration, this.loader.ships);
  }

  /**
   * Update fleet status (alive counts)
   */
  updateFleetStatus() {
    if (!this.currentState || !this.loader?.hud) return;
    const t = this.timeController.currentTime;
    const hud = this.loader.hud;
    const sides = this.scoreboard.update(this.currentState.ships, this.currentState.torpedoes, this.loader.ships, hud, t);
    this.lastSides = sides;
    if (!this.scene.cleanView && (!this.mobile.active || this.mobile.panel === 'ships')) {
      this.registry.update(this.currentState.ships, t, hud.kills, hud.fittings);
      updateRegistryHeat(this.scene.heat, t);
    }
    this.killFeed.update(hud.kills, t, hud, this.mobile.active ? this.selectedShipId : null);
    // A dying ship is a confirmed kill counting down to its reactor
    // detonation; the banner waits for the end of a replayed recording (a
    // live battle's verdict is the live end card's, never both).
    const over = resultBannerDue(t, this.loader.duration, this.live);
    this.resultBanner.update(over, hud.result, sides, this.loader.duration);
  }

  /**
   * Select a ship
   */
  selectShip(shipId, { keepDecision = false } = {}) {
    // Update selection state
    this.selectedShipId = shipId;
    if (!keepDecision) this.decisions.selectShip(shipId);

    // Update ship list UI
    this.registry.select(shipId);

    // Show telemetry panel
    this.elements.shipTelemetry.classList.remove('hidden');
    this.mobile.selectionChanged();

    // Update telemetry header
    const shipInfo = this.loader.ships[shipId];
    this.elements.shipName.textContent = shipInfo?.name || shipId;
    this.elements.shipClass.textContent = getShipClassName(shipInfo?.type || 'destroyer');
    this.elements.shipDesignation.textContent = shipId.toUpperCase().replace('_', '-');

    // Update ship silhouette based on ship type
    this.updateShipSilhouette(shipInfo?.type || 'destroyer');

    // Set faction color
    const faction = shipInfo?.faction || (shipId.startsWith('alpha') ? 'alpha' : 'beta');
    this.elements.shipName.style.color = faction === 'alpha'
      ? 'var(--alpha-primary)'
      : 'var(--beta-primary)';

    // A deep link or a tap while leaving the approach can precede the
    // first interpolated pose. Frame it as soon as the ship has a position.
    this.pendingEvidenceFocus = null;
    if (this.currentState?.ships[shipId]) {
      this.trackShip(shipId, this.cameraController.mode === 'follow' ? 'follow' : 'orbit');
    } else this.pendingEvidenceFocus = shipId;
  }

  trackShip(shipId, mode = 'orbit') {
    if (!this.currentState?.ships[shipId]) return;
    this.cameraController.focusOnShip(shipId, this.currentState.ships, this.directorFrame(true).orbitWidth);
    this.setCameraMode(mode, shipId);
  }

  /**
   * Deselect current ship
   */
  deselectShip() {
    this.selectedShipId = null;
    this.pendingEvidenceFocus = null;
    this.elements.shipTelemetry.classList.add('hidden');
    this.mobile.selectionChanged();

    this.registry.select(null);

    this.setCameraMode('free');
  }

  showFleetView() {
    if (!this.isInitialized) return;
    this.deselectShip();
    this.cameraController.focusFleet(this.currentState?.ships, this.directorFrame(true));
  }

  jumpToBurn(terminal, burnFrame = this.cameraController.burnView?.burnFrame) {
    const fx = this.scene.weapons;
    fx.prepare(this.loader);
    let cues = fx.burnCues(terminal);
    if (!cues.length && terminal) cues = fx.burnCues(false);
    if (!cues.length) return false;
    const active = this.cameraController.burnView;
    const t = this.timeController.currentTime;
    const i = cues.findIndex(c => c.id === active?.id && c.t === active.t && Math.abs(t - c.t) < 1);
    const cue = i >= 0 ? cues[(i + 1) % cues.length] : cues.find(c => c.t >= t) || cues[0];
    this.setLiveFollow(false);
    this.deselectShip();
    this.needsFleetFraming = false;
    this.cameraController.focusBurn({ ...cue, burnFrame });
    const tr = fx.timeline.torpedoes.get(cue.id);
    this.timeController.seek(cue.t + Math.min(0.28, (tr.end - cue.t) / 2));
    return true;
  }

  updateBurnButton() {
    const button = document.getElementById('burnBtn');
    const fx = this.scene.weapons;
    const shot = this.cameraController.burnView;
    const track = shot && fx.timeline.torpedoes.get(shot.id);
    const status = !track ? 'BURN' : !track.power ? 'COAST' : track.power < 1 ? 'BOOST'
      : track.recordedPhase ? 'TERMINAL' : 'EST. TERMINAL';
    if (button.dataset.phase !== status) {
      button.dataset.phase = status;
      button.firstChild.textContent = status + ' ';
      button.classList.toggle('active', !!shot);
    }
    button.classList.toggle('hidden', !fx.torpedoes.length);
  }

  /** H toggles a clean render without overwriting label, track or panel preferences. */
  setCleanView(on) {
    this.scene.cleanView = on;
    document.getElementById('app').classList.toggle('clean-view', on);
    this._frameAt = 0;
    if (this.mobile.active) this.resizeBattleView();
  }

  /**
   * Hull scale: auto (real size up close, a readable floor at distance),
   * true (always real size) or cinematic (the fixed ~60x exaggeration).
   * S cycles; ?scale= sets it for one page load (render/Scale.js).
   */
  cycleScaleMode() {
    if (!this.scene) return;
    const before = this.scene.scaleMode;
    const mode = this.scene.cycleScaleMode();
    // a fleet framing depends on the mode's floors: frame it again
    const cam = this.cameraController;
    if (cam?.fleetFramed && !cam.director.enabled && (before === 'cinematic') !== (mode === 'cinematic')) {
      cam.focusFleet(this.currentState?.ships, this.directorFrame(true));
    }
    this.syncScaleButton();
  }

  syncScaleButton() {
    const button = document.getElementById('scaleBtn');
    if (!button || !this.scene) return;
    const mode = this.scene.scaleMode;
    button.innerHTML = `SCALE ${SCALE_LABELS[mode] || mode.toUpperCase()} <kbd>S</kbd>`;
    button.classList.toggle('active', mode !== 'cinematic');
    button.title = `${SCALE_TITLES[mode] || ''} (S cycles auto / true / cinematic)`;
  }

  /** C: the whole contact layer (brackets, chips, wave chips) and the engagement lines on / off. */
  toggleContacts() {
    this.contacts.enabled = !this.contacts.enabled;
    this.syncLabelButton();
  }

  /**
   * Label density (TacticalLayout): auto - compact chips, crowded ships
   * grouped, cards for the selected / dying ship; minimal - brackets only;
   * full - every ship's card. L or the LABELS button cycles (turning the
   * layer back on if C had hidden it); the choice is saved.
   */
  cycleLabelMode() {
    if (!this.contacts.enabled) { this.toggleContacts(); return; }
    this.setLabelMode(nextLabelMode(this.contacts.mode));
  }

  setLabelMode(mode, persist = true) {
    this.contacts.setMode(mode);
    if (this.scene?.weapons?.engagements) this.scene.weapons.engagements.mode = this.contacts.mode;
    if (this.tracks) this.tracks.othersPathOnly = this.contacts.mode !== 'full';
    if (persist) { try { saveLabelMode(window.localStorage, this.contacts.mode); } catch { /* not persisted */ } }
    this.syncLabelButton();
  }

  syncLabelButton() {
    const button = document.getElementById('contactsBtn');
    if (!button) return;
    const on = this.contacts.enabled;
    button.innerHTML = `LABELS ${on ? this.contacts.mode.toUpperCase() : 'OFF'} <kbd>L</kbd>`;
    button.classList.toggle('active', on);
    button.setAttribute('aria-pressed', String(on));
    button.title = 'Label density: auto (compact chips, crowded ships grouped) / minimal (brackets) / full (every card). L cycles, C hides all labels and engagement lines';
  }

  /**
   * Update the ship silhouette SVG based on ship type
   */
  updateShipSilhouette(shipType) {
    const silhouetteSvg = document.querySelector('.ship-outline');
    if (silhouetteSvg) {
      silhouetteSvg.innerHTML = generateShipSVG(shipType);

      // Re-cache the armor face elements after SVG update
      this.elements.armorNose = document.getElementById('armorNose');
      this.elements.armorLateral = document.getElementById('armorLateral');
      this.elements.armorTail = document.getElementById('armorTail');
    }
  }

  /**
   * Compute live reactor meltdown / detonation state for a ship at currentTime,
   * locked to DamageTimeline.shipDetonationTime so the 3D cutaway blast fires
   * in exact sync with the 3D scene explosion.
   */
  getShipReactorState(shipId, currentTime, shipState = null) {
    const timeline = this.scene?.damageFX?.timeline;
    const sd = timeline?.ships?.get(shipId);
    const death = this.scene?.deathInfo?.[shipId] || null;
    const detTime = death
      ? shipDetonationTime(death, sd?.deathTime ?? null)
      : detonationTime(sd);
    const blastAge = detTime !== null && currentTime >= detTime ? currentTime - detTime : null;
    const ttd = detTime !== null && currentTime < detTime ? detTime - currentTime : null;
    const dying = Boolean(
      shipState?.dying ||
      (sd?.dyingStart !== null && sd?.dyingStart !== undefined && currentTime >= sd.dyingStart && blastAge === null)
    );
    const destroyed = Boolean(shipState?.destroyed || blastAge !== null);
    const { heat, progress } = reactorFailureAt(sd, currentTime, death);
    return { dying, destroyed, detTime, blastAge, ttd, heat, progress, flashPower: death?.flashPower ?? 1 };
  }

  /**
   * Update ship telemetry panel
   */
  updateShipTelemetry(state) {
    const damage = this.selectedShipId && this.loader?.getShipDamageAt(
      this.selectedShipId, this.timeController?.currentTime || 0);
    if (!state) {
      // Ship destroyed or state unavailable
      this.elements.hullBar.style.width = '0%';
      this.elements.hullValue.textContent = 'DESTROYED';
      this.elements.thrustBar.style.width = '0%';
      this.elements.thrustValue.textContent = '-';
      this.elements.maneuverValue.textContent = '-';
      this.elements.positionValue.textContent = '-';
      this.elements.velocityValue.textContent = '-';
      if (this.elements.targetValue) {
        this.elements.targetValue.textContent = '-';
      }
      this.fitCard.update(null);
      if (this.selectedShipId && this.loader) {
        this.updateArmorDisplay(this.selectedShipId, null, damage);
        this.updateModuleDisplay(this.selectedShipId, null, damage);
      }
      return;
    }

    const hull = Math.max(0, Math.min(100, state.hull ?? 100));
    const thrust = (state.thrust || 0) * 100;

    this.elements.hullBar.style.width = `${hull}%`;
    this.elements.hullValue.textContent = state.destroyed ? 'DESTROYED'
      : state.dying ? 'REACTOR CRITICAL' : `${hull.toFixed(0)}%`;

    this.elements.thrustBar.style.width = `${thrust}%`;
    this.elements.thrustValue.textContent = `${thrust.toFixed(0)}%`;

    this.elements.maneuverValue.textContent = state.maneuver || 'MAINTAIN';

    // Position in km
    const pos = state.position;
    if (pos && pos.length >= 3) {
      this.elements.positionValue.textContent = `(${(pos[0]/1000).toFixed(0)}, ${(pos[1]/1000).toFixed(0)}, ${(pos[2]/1000).toFixed(0)}) km`;
    } else {
      this.elements.positionValue.textContent = '-';
    }

    // Velocity magnitude in km/s
    const vel = state.velocity;
    if (vel && vel.length >= 3) {
      const speed = Math.sqrt(vel[0]*vel[0] + vel[1]*vel[1] + vel[2]*vel[2]) / 1000;
      this.elements.velocityValue.textContent = `${speed.toFixed(1)} km/s`;
    } else {
      this.elements.velocityValue.textContent = '-';
    }

    // Target info
    if (this.elements.targetValue && this.loader) {
      const targetInfo = this.loader.getShipTargetAt(this.selectedShipId, this.timeController?.currentTime || 0);
      if (targetInfo) {
        this.elements.targetValue.textContent = targetInfo.target_name || targetInfo.target_id || '-';
      } else {
        this.elements.targetValue.textContent = '-';
      }
    }

    // Update armor and module status
    if (this.selectedShipId && this.loader) {
      this.updateArmorDisplay(this.selectedShipId, state, damage);
      this.updateModuleDisplay(this.selectedShipId, state, damage);
      this.fitCard.update(fittingsAt(this.loader.hud?.fittings, this.selectedShipId, this.timeController?.currentTime || 0),
        !!(state.dying || state.destroyed));
    }
  }

  /**
   * Update armor schematic display
   */
  updateArmorDisplay(shipId, shipState = null, damageState = this.loader.getShipDamageAt(shipId, this.timeController?.currentTime || 0)) {
    const currentTime = this.timeController?.currentTime || 0;

    if (!damageState) return;

    const reactorState = this.getShipReactorState(shipId, currentTime, shipState);
    const blown = reactorState.blastAge !== null && reactorState.blastAge >= 0.35;
    const { armor, initialArmor, armorPanels, initialArmorPanels } = damageState;

    // Update each armor section
    const sections = ['nose', 'lateral', 'tail'];
    const elements = {
      nose: { bar: this.elements.armorNoseBar, value: this.elements.armorNoseValue, face: this.elements.armorNose },
      lateral: { bar: this.elements.armorLateralBar, value: this.elements.armorLateralValue, face: this.elements.armorLateral },
      tail: { bar: this.elements.armorTailBar, value: this.elements.armorTailValue, face: this.elements.armorTail }
    };

    for (const section of sections) {
      const remaining = blown ? 0 : armor[section];
      const initial = initialArmor[section] || 100;
      const percent = (remaining / initial) * 100;
      const el = elements[section];

      if (!el.bar || !el.value) continue;

      // Update bar width
      el.bar.style.width = `${percent}%`;

      // Update value text
      el.value.textContent = `${remaining.toFixed(0)}cm`;

      // Get the parent armor-reading element for label color
      const readingEl = el.bar.closest('.armor-reading');

      // Update visual state classes - all green/yellow/red based on damage
      el.bar.classList.remove('damaged', 'critical');
      if (readingEl) readingEl.classList.remove('damaged', 'critical');
      if (el.face) {
        el.face.classList.remove('highlight', 'damaged', 'critical');
        el.face.classList.add('highlight');
      }

      if (percent < 25) {
        el.bar.classList.add('critical');
        if (readingEl) readingEl.classList.add('critical');
        if (el.face) el.face.classList.add('critical');
      } else if (percent < 60) {
        el.bar.classList.add('damaged');
        if (readingEl) readingEl.classList.add('damaged');
        if (el.face) el.face.classList.add('damaged');
      }
    }

    // Update interactive 3D cutaway & sectioned armor hologram
    if (this.shipCutaway3D) {
      const shipInfo = this.loader?.ships?.[shipId];
      const shipType = shipInfo?.type || 'destroyer';
      const timeline = this.scene?.damageFX?.timeline;
      const sd = timeline?.ships?.get(shipId);
      const count = sd?.marks ? marksUpTo(sd.marks, currentTime) : 0;
      const marks = count > 0 ? sd.marks.slice(Math.max(0, count - 14), count) : [];
      this.shipCutaway3D.update(shipId, shipType, damageState, marks, currentTime, reactorState);
      if (this.hullInspector.open) this.hullInspector.refresh(sd?.marks, currentTime, damageState, blown);
    }

    // Update sectioned multi-sided lateral armor belt grid when present
    const gridEl = this.elements.armorPanelGrid;
    if (gridEl) {
      if (!armorPanels || Object.keys(armorPanels).length === 0) {
        gridEl.classList.add('hidden');
      } else {
        gridEl.classList.remove('hidden');
        const hasMid = Object.prototype.hasOwnProperty.call(armorPanels, 'port_mid');
        const bands = hasMid ? ['fwd', 'mid', 'aft'] : ['fwd', 'aft'];
        const rowCls = hasMid ? 'armor-panel-row bands-3' : 'armor-panel-row bands-2';
        const faces = [
          ['port', 'PORT'],
          ['starboard', 'STBD'],
          ['dorsal', 'DORS'],
          ['ventral', 'VENT'],
        ];
        const fallbackInit = initialArmor.lateral || 100;
        let html = `<div class="${rowCls}"><span></span>${bands.map(b => `<span class="armor-panel-hdr">${b.toUpperCase()}</span>`).join('')}</div>`;
        for (const [faceKey, label] of faces) {
          let cells = `<span class="armor-panel-face">${label}</span>`;
          for (const band of bands) {
            const key = `${faceKey}_${band}`;
            const cur = blown ? 0 : Number(armorPanels[key] ?? 0);
            const init = Number(initialArmorPanels?.[key] ?? fallbackInit) || 1;
            const pct = (cur / init) * 100;
            const cls = cur <= 0.05 ? 'breached' : pct < 25 ? 'critical' : pct < 65 ? 'damaged' : '';
            cells += `<span class="armor-panel-cell ${cls}">${cur <= 0.05 ? '0' : cur.toFixed(0)}</span>`;
          }
          html += `<div class="${rowCls}">${cells}</div>`;
        }
        if (this._armorHtml !== html) {
          gridEl.innerHTML = html;
          this._armorHtml = html;
        }
      }
    }
  }

  /**
   * Update module status display
   */
  updateModuleDisplay(shipId, shipState, damageState) {
    const currentTime = this.timeController?.currentTime || 0;

    if (!damageState || !this.elements.moduleGrid) return;

    const reactorState = this.getShipReactorState(shipId, currentTime, shipState);
    const reactorBlown = reactorState.blastAge !== null && reactorState.blastAge >= 0;
    const { modules } = damageState;

    // Preserve the existing nodes until something they show changes.
    const moduleKey = JSON.stringify([reactorBlown, modules]);
    if (this._moduleKey === moduleKey) return;
    this._moduleKey = moduleKey;
    this.elements.moduleGrid.innerHTML = '';

    // Module icons based on name
    const getModuleIcon = (name) => {
      const lowerName = name.toLowerCase();
      if (lowerName.includes('weapon') || lowerName.includes('coiler') || lowerName.includes('cannon') || lowerName.includes('spinal')) return '⚔';
      if (lowerName.includes('pd') || lowerName.includes('point defense') || lowerName.includes('laser')) return '◎';
      if (lowerName.includes('engine') || lowerName.includes('drive')) return '◈';
      if (lowerName.includes('reactor')) return '⬡';
      if (lowerName.includes('bridge')) return '◉';
      if (lowerName.includes('sensor')) return '◐';
      if (lowerName.includes('hull')) return '▣';
      if (lowerName.includes('fuel') || lowerName.includes('tank')) return '◯';
      if (lowerName.includes('magazine') || lowerName.includes('ammo')) return '▪';
      if (lowerName.includes('armor')) return '▦';
      return '◇';
    };

    // Sort modules: destroyed first, then damaged, then operational
    const sortedModules = Object.entries(modules).sort((a, b) => {
      const statusOrder = { destroyed: 0, damaged: 1, operational: 2 };
      return (statusOrder[a[1].status] || 2) - (statusOrder[b[1].status] || 2);
    });

    // Add module items
    for (const [key, module] of sortedModules) {
      const icon = getModuleIcon(key);
      const displayName = key.replace(/_/g, ' ').toUpperCase();
      const status = reactorBlown ? 'destroyed' : (module.status || 'operational');
      const health = reactorBlown ? 0 : (module.health ?? 100);

      const item = document.createElement('div');
      item.className = `module-item ${status}`;

      // Show health percentage
      let statusText;
      if (status === 'destroyed') {
        statusText = 'DESTROYED';
      } else if (status === 'damaged' && module.health == null) {
        statusText = 'DAMAGED';
      } else if (health < 100) {
        statusText = `${health.toFixed(0)}%`;
      } else {
        statusText = 'OK';
      }

      // Module keys come from the recording: build with textContent
      const info = document.createElement('div');
      info.className = 'module-info';
      for (const [cls, text] of [['module-name', displayName], ['module-status', statusText]]) {
        const span = document.createElement('span');
        span.className = cls;
        span.textContent = text;
        info.appendChild(span);
      }
      const iconEl = document.createElement('div');
      iconEl.className = 'module-icon';
      iconEl.textContent = icon;
      item.append(iconEl, info);

      this.elements.moduleGrid.appendChild(item);
    }

    // If no modules found, show placeholder
    if (this.elements.moduleGrid.children.length === 0) {
      this.elements.moduleGrid.innerHTML = `
        <div class="module-item operational">
          <div class="module-icon">◇</div>
          <div class="module-info">
            <span class="module-name">SYSTEMS</span>
            <span class="module-status">NOMINAL</span>
          </div>
        </div>
      `;
    }
  }

  /**
   * Set camera mode
   */
  setCameraMode(mode, shipId = this.selectedShipId) {
    // Update buttons
    this.elements.followBtn.classList.toggle('active', mode === 'follow');
    this.elements.orbitBtn.classList.toggle('active', mode === 'orbit');
    this.elements.freeBtn.classList.toggle('active', mode === 'free');

    // Set camera mode
    this.cameraController.setMode(mode, shipId);
  }

  /**
   * Toggle playback
   */
  togglePlayback() {
    if (this.timeController) {
      this.timeController.toggle();
      if (!this.timeController.isPlaying) {
        this.setLiveFollow(false); // pausing releases the live head
      }
      this.updatePlayPauseButton();
    }
  }

  /**
   * Update play/pause button state
   */
  updatePlayPauseButton() {
    this.elements.playPauseBtn.setAttribute('aria-label', this.timeController?.isPlaying ? 'Pause' : 'Play');
    const playIcon = this.elements.playPauseBtn.querySelector('.play');
    const pauseIcon = this.elements.playPauseBtn.querySelector('.pause');

    if (this.timeController?.isPlaying) {
      playIcon.classList.add('hidden');
      pauseIcon.classList.remove('hidden');
    } else {
      playIcon.classList.remove('hidden');
      pauseIcon.classList.add('hidden');
    }
  }

  /**
   * Set playback speed
   */
  setPlaybackSpeed(speed) {
    if (!Number.isFinite(speed)) return;
    this.playbackSpeed = speed;
    if (this.mobile?.active) this.mobile.speed.value = String(speed);
    this.timeController?.setSpeed(speed);
  }

  /**
   * Update time display
   */
  updateTimeDisplay(time, duration) {
    // Only update input if it's not focused (user might be typing)
    if (document.activeElement !== this.elements.timeInput) {
      const text = this.formatTime(time);
      if (this.elements.timeInput.value !== text) this.elements.timeInput.value = text;
    }
    setText(this.elements.missionTime, this.formatTimeFull(time));

    // 0.05 % of the bar is under a pixel: at 1x that is a few writes a
    // second instead of a layout of the transport bar on every frame
    const progress = (time / duration) * 100;
    const place = `${(Math.round(progress * 20) / 20).toFixed(2)}%`;
    setStyle(this.elements.timelineProgress, 'width', place);
    setStyle(this.elements.timelineHandle, 'left', place);
    const value = String(Math.round(progress * 10));
    if (this.elements.timeline.value !== value) this.elements.timeline.value = value;
  }

  /**
   * Bring the time-indexed HUD panels (combat log, command net) to the
   * playhead. Both are pure functions of (time, index): a parked playhead
   * re-renders nothing, a backward seek prunes, late live events append once.
   */
  processEvents() {
    const currentTime = this.timeController.currentTime;
    const complete = !this.live || !!this.live.ended;
    this.combatLog.setIndex(this.loader.hud);
    this.combatLog.update(currentTime);
    this.commsFeed.setIndex(this.loader.hud, complete);
    this.commsFeed.update(currentTime);
    this.lastTime = currentTime;
  }

  // ==================== Spectator HUD ====================

  initHud() {
    const $ = id => document.getElementById(id);
    this.registry = new Registry({ root: $('shipRegistry'), alpha: this.elements.alphaShips, beta: this.elements.betaShips,
      onSelect: id => this.selectShip(id), onHover: id => this.contacts?.setHover(id) });
    this.combatLog = new CombatLog({ list: this.elements.eventList, chips: $('eventLogFilters'),
      onSeek: row => this.hudSeek(row.t, row.shipId) });
    this.scoreboard = new Scoreboard({ root: $('scoreboard') });
    this.resultBanner = new ResultBanner({ root: $('resultBanner') });
    this.killFeed = new KillFeed({ root: $('killFeed'), onSeek: kill => this.hudSeek(kill.t - 5, kill.shipId) });
    this.fitCard = new FittingsCard({ root: $('fitCard') });
    this.shipCutaway3D = new ShipCutaway3D($('shipCutawayCanvas'), {
      tooltipEl: $('cutawayReadout'),
    });
    this.hullInspector = new HullInspector(this);
    const modeContainer = $('cutawayModes');
    modeContainer?.addEventListener('click', (e) => {
      const btn = e.target.closest?.('.cutaway-btn');
      if (!btn?.dataset?.mode) return;
      this.shipCutaway3D.setMode(btn.dataset.mode);
      for (const b of modeContainer.querySelectorAll('.cutaway-btn')) {
        b.classList.toggle('active', b === btn);
      }
    });
    const presetContainer = $('cutawayPresets');
    const spinBtn = $('cutawaySpinBtn');
    this.shipCutaway3D._onSpinStateChange = (spinning) => {
      spinBtn?.classList.toggle('active', !!spinning);
    };
    presetContainer?.addEventListener('click', (e) => {
      const btn = e.target.closest?.('.cutaway-preset');
      if (!btn) return;
      if (btn === spinBtn) {
        const spinning = this.shipCutaway3D.toggleAutoRotate();
        spinBtn.classList.toggle('active', spinning);
      } else if (btn.dataset?.preset) {
        this.shipCutaway3D.setPreset(btn.dataset.preset);
      }
    });
    this.timelineMarkers = new TimelineMarkers({ events: $('timelineMarkers'), checkpoints: $('timelineCheckpoints'),
      onSeek: (t, shipId) => this.hudSeek(t, shipId) });
    this.commsFeed = new CommsFeed({
      root: $('commsFeed'),
      onSeek: row => this.hudSeek(row.t, row.shipId),
      onWhy: row => this.decisions.openAt(row.shipId, row.decisionId),
      onOpenChange: (open, user) => {
        const button = $('commsBtn');
        button?.classList.toggle('active', open);
        button?.setAttribute('aria-pressed', String(open));
        document.body.classList.toggle('comms-open', open);
        this.mobile?.changed('net', open);
        // Only the viewer's own toggle is remembered, never the width-based default
        if (user) try { window.localStorage.setItem('aic.viewer.commsOpen', open ? '1' : '0'); } catch { /* not persisted */ }
      },
      resolveImage: v => this.loader?.sourceData?.assets?.[v.ref]?.content?.[v.part]?.image_url?.url || null,
      onImage: (src, caption) => showLightbox(document, src, caption)
    });
    $('commsBtn')?.addEventListener('click', () => this.toggleComms());
    this.approachView = new ApproachView({
      overlay: $('approachOverlay'),
      onEnterBattle: () => {
        if (!this.timeController) return;
        this.setLiveFollow(false);
        this.timeController.seek(0);
        this.timeController.play();
        this.updatePlayPauseButton();
      },
      onOpenChange: (open) => {
        const btn = $('approachBtn');
        btn?.classList.toggle('active', open);
        btn?.setAttribute('aria-expanded', String(open));
        if (open) {
          this.resumeAfterApproach = this.approachView.autoEnterBattle || this.timeController?.isPlaying;
          this.timeController?.pause();
        } else if (this.resumeAfterApproach) {
          this.timeController?.play();
        }
        if (this.timeController) this.updatePlayPauseButton();
      },
    });
  }

  /** Configure pre-battle ApproachView, 3D Orbital Relay sphere, and HUD badge from recording provenance. */
  setupApproachAndObjective() {
    const prov = this.loader?.sourceData?.provenance || {};
    const approachPhase = prov.approach_phase || null;
    const objectiveResult = prov.objective_result || null;
    this._relayLastHudTime = -999;
    this._lastRelayState = null;

    const hasApproach = this.approachView?.setData(approachPhase, objectiveResult, this.loader?.ships);
    const approachBtn = document.getElementById('approachBtn');
    approachBtn?.classList.toggle('hidden', !hasApproach);

    const obj = approachPhase?.objective || objectiveResult?.objective || null;
    this.scene?.setOrbitalObjective(obj, approachPhase);
    const relayBadge = document.getElementById('relayBadge');
    relayBadge?.classList.toggle('hidden', !obj);
    if (obj) {
      this.updateRelayObjectiveHud(0, true);
    }
  }

  /** Update the live Orbital Relay HUD badge and 3D capture-zone animation for the active battle time. */
  updateRelayObjectiveHud(currentTime, force = false) {
    const prov = this.loader?.sourceData?.provenance || {};
    const approachPhase = prov.approach_phase || null;
    const objectiveResult = prov.objective_result || null;
    if (!approachPhase?.objective && !objectiveResult?.objective) return;

    // Refresh on any seek while paused, including subsecond rewinds.
    let state = this._lastRelayState || null;
    if (force || currentTime < this._relayLastHudTime ||
        (!this.timeController.isPlaying && currentTime !== this._relayLastHudTime) ||
        currentTime - this._relayLastHudTime >= 0.25 ||
        (state && !state.closed && currentTime >= state.missionDeadlineS - (approachPhase?.handoff_time_s || 0))) {
      this._relayLastHudTime = currentTime;
      state = computeRelayScoreAt(
        this.loader?.simTrace,
        this.loader?.ships,
        approachPhase,
        currentTime,
        objectiveResult
      );
      this._lastRelayState = state;
      const badge = document.getElementById('relayBadge');
      const textEl = document.getElementById('relayBadgeText');
      if (badge && textEl && state) {
        badge.classList.toggle('active-window', state.inWindow);
        badge.classList.toggle('leader-alpha', state.leader === 'alpha');
        badge.classList.toggle('leader-beta', state.leader === 'beta');
        badge.style.setProperty('--progress', `${state.windowProgress * 100}%`);
        const shortName = state.name.replace(/^Orbital\s+/i, '').toUpperCase();
        const zone = `A ${state.alphaInsidePts} · B ${state.betaInsidePts} PT`;
        const visit = 'Click to frame the zone, then click again to inspect the station.';
        badge.title = `${state.name} · ${state.radiusKm} km · Holding it: ${zone}. ${state.defender.toUpperCase()} holds ties. ${visit}`;
        if (state.inWindow || state.closed) {
          const label = state.closed ? 'FINAL' : `LIVE ${Math.ceil(state.secondsRemaining)}s`;
          const points = v => v.toLocaleString(undefined, { maximumFractionDigits: 2 });
          textEl.textContent = `${shortName} · ${label} · A ${points(state.alphaPointSeconds)} / B ${points(state.betaPointSeconds)} pt-s`;
        } else {
          const inZone = (state.alphaInsideCount || state.betaInsideCount)
            ? ` · IN ZONE ${zone}`
            : '';
          textEl.textContent = `${shortName} · SCORES IN ${this.formatTime(state.secondsToWindow)}${inZone}`;
        }
      }
    }
    this.scene?.updateOrbitalObjective(currentTime, state);
  }

  /** Per-recording HUD setup (initializeBattle). */
  resetHud() {
    this.scoreboard.populate(this.loader.ships, this.loader.hud);
    this.resultBanner.reset();
    this.killFeed.clear();
    this.combatLog.clear();
    this.commsFeed.clear();
    // The command net stays closed in a replay unless the viewer opened it
    // last time (N, remembered): open, it takes a third of the battle view
    // and the fleet framing, and the kill feed and timeline markers already
    // carry the story. A live battle opens it where there is room - the
    // commanders' traffic arriving is the broadcast.
    let saved = null;
    try { saved = window.localStorage.getItem('aic.viewer.commsOpen'); } catch { /* default */ }
    this.commsFeed.setOpen(saved != null ? saved === '1' : !!this.live && window.innerWidth >= 1100);
  }

  toggleComms() {
    const next = commsToggle(this.commsFeed.open, this.decisions.open);
    this.commsFeed.setOpen(next.open, true);
    if (next.closeDecisions) this.decisions.setOpen(false);
  }

  /** HUD click-through (log row, comms row, kill toast, timeline marker): pause at t and frame the ship. */
  hudSeek(t, shipId = null) {
    if (!this.timeController) return;
    this.setLiveFollow(false);
    this.timeController.pause();
    this.timeController.seek(Math.max(0, Math.min(t, this.timeController.duration)));
    this.updatePlayPauseButton();
    if (shipId && this.loader?.ships[shipId]) this.pendingEvidenceFocus = shipId;
  }

  /**
   * Format time as MM:SS
   */
  formatTime(seconds) {
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
  }

  /**
   * Format time as HH:MM:SS
   */
  formatTimeFull(seconds) {
    const hours = Math.floor(seconds / 3600);
    const mins = Math.floor((seconds % 3600) / 60);
    const secs = Math.floor(seconds % 60);
    return `${hours.toString().padStart(2, '0')}:${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
  }

  /**
   * Parse time string to seconds
   * Accepts: "MM:SS", "HH:MM:SS", or raw seconds (e.g., "125")
   */
  parseTime(timeStr) {
    if (!timeStr || typeof timeStr !== 'string') return null;

    const trimmed = timeStr.trim();

    // Try parsing as raw number (seconds)
    if (/^\d+(\.\d+)?$/.test(trimmed)) {
      return parseFloat(trimmed);
    }

    // Try parsing as MM:SS or HH:MM:SS
    const parts = trimmed.split(':');
    if (parts.length === 2) {
      // MM:SS
      const mins = parseInt(parts[0], 10);
      const secs = parseFloat(parts[1]);
      if (!isNaN(mins) && !isNaN(secs)) {
        return mins * 60 + secs;
      }
    } else if (parts.length === 3) {
      // HH:MM:SS
      const hours = parseInt(parts[0], 10);
      const mins = parseInt(parts[1], 10);
      const secs = parseFloat(parts[2]);
      if (!isNaN(hours) && !isNaN(mins) && !isNaN(secs)) {
        return hours * 3600 + mins * 60 + secs;
      }
    }

    return null;
  }

  /**
   * Seek to the time entered in the time input field
   */
  seekToInputTime() {
    if (!this.timeController) return;

    const inputValue = this.elements.timeInput.value;
    const targetTime = this.parseTime(inputValue);

    if (targetTime !== null) {
      // Clamp to valid range
      const clampedTime = Math.max(0, Math.min(targetTime, this.timeController.duration));
      // A real jump (not the display refresh on blur) releases the live head
      if (Math.abs(clampedTime - this.timeController.currentTime) > 0.5) {
        this.setLiveFollow(false);
      }
      this.timeController.seek(clampedTime);
    }

    // Update display to show actual current time (in case of invalid input or clamping)
    this.elements.timeInput.value = this.formatTime(this.timeController.currentTime);
  }

  /** Another graphics tier brings other shaders: the picture stands still until they are compiled, the page does not. */
  async recompileShaders() {
    const { scene } = this, start = performance.now();
    this.recompiling = true;
    try {
      await scene.compileShaders((done, total) => {
        if (scene !== this.scene || done === total || performance.now() - start < 400) return;
        this.elements.loading.classList.remove('hidden');
        this.showCompiling(done, total, scene.gfx.auto ? 'Slow picture, lighter graphics: compiling shaders…' : undefined);
      });
    } finally {
      this.recompiling = false;
      if (scene === this.scene) this.hideLoading();
    }
  }

  showCompiling(done, total, what = 'Compiling shaders…') {
    this.setLoadingStatus(`${what} ${done} of ${total}`);
    this.setLoadingProgress(60 + 40 * done / total);
  }

  // Loading helpers
  showLoading() {
    this.setLoadingProgress(5);
    this.elements.loading.classList.remove('hidden');
  }

  hideLoading() {
    this.elements.loading.classList.add('hidden');
  }

  setLoadingStatus(status) {
    this.elements.loadingStatus.textContent = status;
  }

  setLoadingProgress(percent) {
    this.elements.loadingProgress.style.width = `${percent}%`;
  }

  hideFileSelector() {
    this.elements.fileSelector.classList.add('hidden');
  }

  /**
   * Reset state and show file selector to load a new recording
   */
  resetAndShowFileSelector() {
    this.teardownBattle();
    const params = new URLSearchParams(location.search);
    if (HOSTED || params.has('demo') || params.has('live') || params.has('recording')) {
      // Don't carry a demo's camera and time into a user-selected file.
      window.history.replaceState(null, '', window.location.pathname);
    }
    showFileSelector();
  }

  disposeScene() {
    // OrbitControls can outlive a replay through its document listeners.
    // Unsubscribe first or it keeps the camera, scene and entire trace alive.
    this.cameraController?.dispose();
    this.scene?.controls.removeEventListener('change', this.wakeDisplay);
    this.scene?.dispose();
    this.scene = null;
    this.cameraController = null;
    this.tracks = null;
  }

  /**
   * Stop the battle on screen: polling, playback, the scene and its UI.
   * Shared by the file selector reset and a live battle switch.
   */
  teardownBattle() {
    this.graphicsLost = false;
    document.getElementById('graphicsNotice').classList.add('hidden');
    if (this.scene) this.setCleanView(false);
    if (this.hullInspector.open) this.hullInspector.root.close();
    this.decisions.setOpen(false);
    this.approachView?.setData(null);
    this._lastRelayState = null;
    document.getElementById('approachBtn')?.classList.add('hidden');
    document.getElementById('relayBadge')?.classList.add('hidden');
    this.pendingEvidenceFocus = null;
    // Leaving live mode: stop polling, hide the HUD and checkpoint marker
    if (this.live) {
      if (this.live.timer) clearTimeout(this.live.timer);
      if (this.live.uiTimer) clearInterval(this.live.uiTimer);
      this.live = null;
      this.elements.liveHud.classList.add('hidden');
      this.elements.checkpointMarker?.classList.add('hidden');
    }
    this.hideLiveOverlays();

    // Stop animation loop
    if (this.animationId) {
      cancelAnimationFrame(this.animationId);
      this.animationId = null;
      document.getElementById('frameMeter').hidden = true;
    }

    // Stop playback
    if (this.timeController) {
      this.timeController.pause();
    }

    // Tear down the scene: ships, effects, tracks, render targets,
    // listeners and the renderer (the next load builds a fresh one)
    this.disposeScene();

    // Reset state
    this.isInitialized = false;
    this.mobile.resize();
    this.contacts.clear();
    // Drop the old trace and renderer before inflating the next recording.
    // Disposing GPU buffers alone leaves the camera and tracks holding the
    // entire scene and simulation graph reachable while in the archive.
    this.timeController = null;
    this.loader = null;
    document.getElementById('viewControls').classList.add('hidden');
    this.selectedShipId = null;
    this.lastTime = 0;
    this.lastHitEventTime = 0;
    this.lastDestructionTime = 0;
    this.lastMomentTime = 0;
    this.currentState = null;

    // Clear UI: nothing of the old battle may linger into the next one
    // (a live battle switch shows the new draft under this header)
    this.registry.clear();
    this.combatLog.clear();
    this.commsFeed.clear();
    this.killFeed.clear();
    this.resultBanner.reset();
    this.scoreboard.clear();
    this.timelineMarkers.clear();
    this.elements.shipTelemetry.classList.add('hidden');
    this.resetHeader();
  }

  /** Header and transport back to their no-battle state. */
  resetHeader() {
    this.elements.battleName.textContent = 'FLEET BATTLE';
    fitBattleTitle(this.elements.battleName, 'FLEET BATTLE');
    this.elements.missionTime.textContent = this.formatTimeFull(0);
    this.elements.timeInput.value = this.formatTime(0);
    this.elements.totalTime.textContent = this.formatTime(0);
    setStyle(this.elements.timelineProgress, 'width', '0%');
    setStyle(this.elements.timelineHandle, 'left', '0%');
    this.elements.timeline.value = 0;
    this.updatePlayPauseButton();
  }

  delay(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
  }
}

// In the single-file build the module is evaluated with the archive.
// Wait for the first recording to mount the battle controls in both builds.
let visualizer;
export function getVisualizer() {
  if (!visualizer) {
    visualizer = new BattleVisualizer();
    visualizer.init();
    window.visualizer = visualizer;   // browser checks and snapshot capture
  }
  return visualizer;
}
