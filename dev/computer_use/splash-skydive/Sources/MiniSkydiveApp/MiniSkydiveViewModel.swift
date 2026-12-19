import AppKit
import ApplicationServices
import AVFoundation
import Combine
import CoreGraphics
import Foundation
import MiniSkydiveKit
import SwiftUI

/// Central `@MainActor` state store driving the Floating Bar, Menu Bar, Settings, History,
/// OverlayController, BrainLauncher, and SkydiveSessionClient.
@MainActor
final class MiniSkydiveViewModel: ObservableObject {
    private let defaults = UserDefaults.standard
    private let llmKeyAccount = "vision_llm_api_key"
    private let asrKeyAccount = "remote_asr_api_key"

    let brainLauncher = BrainLauncher()
    let session: SkydiveSessionClient
    let overlay = OverlayController()
    let hotkeys = GlobalHotkeyMonitor()

    // Connection & live runtime state
    @Published var connection: ConnectionStatus = .offline
    @Published var connectionNote: String? = nil
    @Published var phase: AgentPhase = .idle
    @Published var phaseLabel: String = "Listening"
    @Published var phaseDetail: String? = nil
    @Published var liveEnabled: Bool = true
    @Published var isSpeaking: Bool = false
    @Published var micLevel: Float = 0
    @Published var draftText: String = ""
    @Published var bubble: LiveBubble? = nil
    @Published var tasks: [TaskRecord] = []
    @Published var activeTask: TaskRecord? = nil

    // Persisted configuration
    @Published var brainWSURL: String {
        didSet { defaults.set(brainWSURL, forKey: "ms.brainWSURL") }
    }
    @Published var driveMode: Bool {
        didSet {
            defaults.set(driveMode, forKey: "ms.driveMode")
            session.setDriveMode(driveMode)
        }
    }
    @Published var letModelSeeOwnWindow: Bool {
        didSet {
            defaults.set(letModelSeeOwnWindow, forKey: "ms.seeOwnWindow")
            session.setIncludeOwnWindows(letModelSeeOwnWindow)
            overlay.setVisibleToCapture(letModelSeeOwnWindow)
        }
    }
    @Published var routeRepliesToCaptions: Bool {
        didSet {
            defaults.set(routeRepliesToCaptions, forKey: "ms.routeCaptions")
            overlay.model.routeRepliesToCaptions = routeRepliesToCaptions
        }
    }

    // Vision LLM + ASR API config
    /// Push-to-talk: the microphone is heard only while the bar's tag or the talk key is held.
    @Published var pushToTalk: Bool {
        didSet {
            defaults.set(pushToTalk, forKey: "ms.pushToTalk")
            applyTalkMode()
        }
    }
    /// The modifier key held to speak (its key code; 0 for none).
    @Published var talkKey: Int {
        didSet {
            defaults.set(talkKey, forKey: "ms.talkKey")
            hotkeys.talkKeyCode = talkKey == 0 ? nil : UInt16(talkKey)
        }
    }
    @Published var isTalking: Bool = false

    static let talkKeys: [(name: String, code: Int)] = [
        ("Right Option", 61), ("Right Command", 54), ("Right Shift", 60), ("Right Control", 62), ("None", 0),
    ]
    var talkKeyName: String { Self.talkKeys.first(where: { $0.code == talkKey })?.name ?? "the key" }

    func applyTalkMode() {
        isTalking = false
        if pushToTalk {
            liveEnabled = false
            isSpeaking = false
            session.setPushToTalk(true)
        } else {
            session.setPushToTalk(false)
            setLive(true)
        }
    }

    func talk(_ down: Bool) {
        guard pushToTalk, connection == .connected, down != isTalking else { return }
        isTalking = down
        if down {
            speaker.stop()
            session.beginTalk()
        } else {
            session.endTalk()
        }
    }

    /// The bar reduced to its status box (with a control to open it again).
    @Published var barCollapsed: Bool = false
    /// Replies and transcripts on one line instead of a card.
    @Published var outputCollapsed: Bool = false
    /// How the app starts: collapsed (status box and one-line replies) or expanded.
    @Published var startCollapsed: Bool {
        didSet { defaults.set(startCollapsed, forKey: "ms.startCollapsed") }
    }

    /// Speak the model's replies aloud as well as showing them (Splash Omni's TTS).
    @Published var speakReplies: Bool {
        didSet {
            defaults.set(speakReplies, forKey: "ms.speakReplies")
            if !speakReplies { speaker.stop() }
        }
    }
    @Published var replyVoice: String {
        didSet {
            defaults.set(replyVoice, forKey: "ms.replyVoice")
            speaker.voice = replyVoice
        }
    }
    /// The user's voice has been measured: quieter voices are ignored (and the microphone
    /// runs without automatic gain, so that loudness means distance).
    @Published var voiceCalibrated: Bool = false
    @Published var voiceCalibrating: Bool = false

    func syncVoiceCalibration() async {
        guard let state = await SkydiveSessionClient.voiceCalibration(wsURL: parsedWSURL) else { return }
        voiceCalibrated = state.calibrated
        voiceCalibrating = state.calibrating
        session.setAutomaticGain(!(state.calibrated || state.calibrating))
    }

    func calibrateVoice() {
        session.setAutomaticGain(false)
        voiceCalibrating = true
        presentBubble(
            LiveBubble(text: "Say one sentence in your normal voice, from where you usually sit.", isTranscript: false, isFinal: true, usesScreenCaption: false),
            autoDismissAfter: 12
        )
        Task {
            _ = await SkydiveSessionClient.voiceCalibration(wsURL: parsedWSURL, action: "start")
            for _ in 0..<32 {  // until the sentence has been heard, or 16 s
                try? await Task.sleep(nanoseconds: 500_000_000)
                await syncVoiceCalibration()
                if !voiceCalibrating { break }
            }
            await syncVoiceCalibration()
        }
    }

    func resetVoiceCalibration() {
        Task {
            _ = await SkydiveSessionClient.voiceCalibration(wsURL: parsedWSURL, action: "reset")
            await syncVoiceCalibration()
        }
    }

    /// True while a reply is being spoken (the bar shows it).
    @Published var isReplying: Bool = false
    let speaker = ReplySpeaker()

    @Published var llmBaseURL: String = ""
    @Published var llmModel: String = ""
    @Published var llmTokenInput: String = ""
    @Published var hasSavedLLMToken: Bool = false

    @Published var asrMode: String = "local" // "local" | "http"
    @Published var asrEndpoint: String = "http://127.0.0.1:8182/v1/audio/transcriptions"
    @Published var asrModel: String = "mlx-community/Qwen3-ASR-1.7B-4bit"
    @Published var asrTokenInput: String = ""
    @Published var hasSavedASRToken: Bool = false

    @Published var configBanner: String? = nil
    @Published var isSavingConfig: Bool = false

    // Multi-device target (macOS Desktop vs Android Phone via ADB)
    @Published var deviceTarget: String = "auto"
    @Published var adbSerial: String = ""
    @Published var adbDevices: [String] = []

    // macOS Permissions snapshot
    @Published var hasScreenPermission: Bool = false
    @Published var hasAccessibilityPermission: Bool = false
    @Published var hasMicPermission: Bool = false
    @Published var screenCaptureBlocked: Bool = false
    @Published var micCaptureBlocked: Bool = false

    private var bubbleDismissWork: DispatchWorkItem?
    private var permissionTimer: Timer?
    private var lastScreenRetryAt: Date = .distantPast
    private var cancellables = Set<AnyCancellable>()
    var onToggleBarRequested: (() -> Void)?

    init() {
        let savedWS = defaults.string(forKey: "ms.brainWSURL") ?? MiniSkydiveConstants.defaultBrainWSURL
        self.brainWSURL = savedWS
        self.driveMode = defaults.object(forKey: "ms.driveMode") == nil ? true : defaults.bool(forKey: "ms.driveMode")
        self.letModelSeeOwnWindow = defaults.bool(forKey: "ms.seeOwnWindow")
        self.routeRepliesToCaptions = defaults.bool(forKey: "ms.routeCaptions")
        self.pushToTalk = defaults.bool(forKey: "ms.pushToTalk")
        self.talkKey = defaults.object(forKey: "ms.talkKey") == nil ? 61 : defaults.integer(forKey: "ms.talkKey")
        self.startCollapsed = defaults.bool(forKey: "ms.startCollapsed")
        self.barCollapsed = defaults.bool(forKey: "ms.startCollapsed")
        self.outputCollapsed = defaults.bool(forKey: "ms.startCollapsed")
        self.speakReplies = defaults.bool(forKey: "ms.speakReplies")
        self.replyVoice = defaults.string(forKey: "ms.replyVoice") ?? "ryan"
        self.llmBaseURL = defaults.string(forKey: "ms.saved.llmBaseURL") ?? ""
        self.llmModel = defaults.string(forKey: "ms.saved.llmModel") ?? ""
        self.asrMode = defaults.string(forKey: "ms.saved.asrMode") ?? "http"
        self.asrEndpoint = defaults.string(forKey: "ms.saved.asrEndpoint") ?? "http://127.0.0.1:8182/v1/audio/transcriptions"
        self.asrModel = defaults.string(forKey: "ms.saved.asrModel") ?? "mlx-community/Qwen3-ASR-1.7B-4bit"
        self.hasSavedLLMToken = KeychainStore.load(account: llmKeyAccount) != nil
        self.hasSavedASRToken = KeychainStore.load(account: asrKeyAccount) != nil

        let url = URL(string: savedWS) ?? URL(string: MiniSkydiveConstants.defaultBrainWSURL)!
        self.session = SkydiveSessionClient(wsURL: url)
        self.session.delegate = self

        overlay.model.routeRepliesToCaptions = routeRepliesToCaptions
        overlay.model.objectWillChange
            .sink { [weak self] _ in self?.objectWillChange.send() }
            .store(in: &cancellables)

        speaker.voice = replyVoice
        speaker.onSpeakingChanged = { [weak self] on in self?.isReplying = on }

        wireHotkeys()
        refreshPermissions()
    }

    var parsedWSURL: URL {
        URL(string: brainWSURL.trimmingCharacters(in: .whitespacesAndNewlines))
            ?? URL(string: MiniSkydiveConstants.defaultBrainWSURL)!
    }

    func startApp() {
        overlay.install()
        overlay.setVisibleToCapture(letModelSeeOwnWindow)
        hotkeys.start()
        refreshPermissions()
        startPermissionWatchdog()
        bootAndConnect()
    }

    func shutdown() {
        permissionTimer?.invalidate()
        permissionTimer = nil
        hotkeys.stop()
        session.disconnect()
        brainLauncher.stopIfOwned()
    }

    func bootAndConnect() {
        let wsURL = parsedWSURL
        session.updateEndpoint(wsURL)
        connection = .connecting
        connectionNote = "Starting local runtime..."

        var env: [String: String] = [:]
        if let savedURL = defaults.string(forKey: "ms.saved.llmBaseURL"), !savedURL.isEmpty {
            env["SKYDIVE_API_BASE_URL"] = savedURL
        }
        if let savedModel = defaults.string(forKey: "ms.saved.llmModel"), !savedModel.isEmpty {
            env["SKYDIVE_MODEL"] = savedModel
        }
        if let savedASRMode = defaults.string(forKey: "ms.saved.asrMode"), !savedASRMode.isEmpty {
            env["SKYDIVE_ASR_MODE"] = savedASRMode
        }
        if let savedASREndpoint = defaults.string(forKey: "ms.saved.asrEndpoint"), !savedASREndpoint.isEmpty {
            env["SKYDIVE_ASR_URL"] = savedASREndpoint
        }
        if let savedASRModel = defaults.string(forKey: "ms.saved.asrModel"), !savedASRModel.isEmpty {
            env["SKYDIVE_ASR_MODEL"] = savedASRModel
        }
        if let llmTok = KeychainStore.load(account: llmKeyAccount) {
            env["SKYDIVE_API_TOKEN"] = llmTok
        }
        if let asrTok = KeychainStore.load(account: asrKeyAccount) {
            env["SKYDIVE_ASR_TOKEN"] = asrTok
        }

        Task {
            let outcome = await brainLauncher.ensureRunning(
                wsURL: wsURL,
                extraEnv: env,
                onProgress: { [weak self] msg in
                    Task { @MainActor in self?.connectionNote = msg }
                }
            )
            switch outcome {
            case .alreadyRunning, .started:
                self.connectionNote = nil
                await self.syncConfigFromBackend()
                await self.syncVoiceCalibration()
                if self.pushToTalk { self.liveEnabled = false }
                self.session.setPushToTalk(self.pushToTalk)
                self.session.connect(
                    liveOn: self.liveEnabled,
                    driveMode: self.driveMode,
                    includeOwnWindows: self.letModelSeeOwnWindow
                )
            case .failed(let msg):
                self.connection = .unreachable
                self.connectionNote = msg
            }
        }
    }

    func syncConfigFromBackend() async {
        Task { await syncDeviceFromBackend(scanADB: false) }
        guard let cfg = await SkydiveSessionClient.fetchRuntimeConfig(wsURL: parsedWSURL) else { return }
        llmBaseURL = cfg.llmBaseURL
        llmModel = cfg.llmModel
        hasSavedLLMToken = cfg.llmHasToken || (KeychainStore.load(account: llmKeyAccount) != nil)
        asrMode = cfg.asrMode
        asrEndpoint = cfg.asrEndpoint
        asrModel = cfg.asrModel
        hasSavedASRToken = cfg.asrHasToken || (KeychainStore.load(account: asrKeyAccount) != nil)
    }

    private var backendHTTPBase: URL {
        var comps = URLComponents(url: parsedWSURL, resolvingAgainstBaseURL: false) ?? URLComponents()
        comps.scheme = (comps.scheme == "wss") ? "https" : "http"
        comps.path = ""
        comps.query = nil
        return comps.url ?? URL(string: "http://127.0.0.1:8790")!
    }

    func syncDeviceFromBackend(scanADB: Bool = false) async {
        var comps = URLComponents(url: backendHTTPBase.appendingPathComponent("v1/device"), resolvingAgainstBaseURL: false)
        if scanADB {
            comps?.queryItems = [URLQueryItem(name: "scan_adb", value: "1")]
        }
        guard let url = comps?.url,
              let (data, resp) = try? await URLSession.shared.data(from: url),
              (resp as? HTTPURLResponse)?.statusCode == 200,
              let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else { return }
        let rawTarget = (obj["configured_target"] as? String) ?? "auto"
        self.deviceTarget = (rawTarget == "android") ? "android" : "auto"
        self.adbSerial = (obj["adb_serial"] as? String) ?? ""
        if let devs = obj["adb_devices"] as? [[String: Any]] {
            self.adbDevices = devs.compactMap { $0["serial"] as? String }
        }
    }

    func applyDeviceTarget(target: String? = nil, serial: String? = nil) {
        let chosenTarget = target ?? deviceTarget
        let chosenSerial = serial ?? adbSerial
        deviceTarget = chosenTarget
        adbSerial = chosenSerial
        let url = backendHTTPBase.appendingPathComponent("v1/device")
        Task {
            var req = URLRequest(url: url)
            req.httpMethod = "POST"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            let body: [String: Any] = ["device_target": chosenTarget, "adb_serial": chosenSerial]
            req.httpBody = try? JSONSerialization.data(withJSONObject: body)
            _ = try? await URLSession.shared.data(for: req)
            await syncDeviceFromBackend(scanADB: chosenTarget == "android")
        }
    }

    func openPhoneConsole() {
        let url = backendHTTPBase.appendingPathComponent("console")
        NSWorkspace.shared.open(url)
    }

    private static func sanitizeASCIIIdentifier(_ raw: String) -> String {
        let zeroWidth = CharacterSet(charactersIn: "\u{200B}\u{200C}\u{200D}\u{FEFF}")
        let stripped = raw.components(separatedBy: zeroWidth).joined()
        let dashChars: [Character] = ["\u{2010}", "\u{2011}", "\u{2012}", "\u{2013}", "\u{2014}", "\u{2015}", "\u{2212}", "\u{FE58}", "\u{FE63}", "\u{FF0D}"]
        var out = String(stripped.map { dashChars.contains($0) ? "-" : $0 })
        out = out.replacingOccurrences(of: "：", with: ":").replacingOccurrences(of: "／", with: "/")
        return out.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    func applyConfig(clearLLMToken: Bool = false, clearASRToken: Bool = false) {
        llmBaseURL = Self.sanitizeASCIIIdentifier(llmBaseURL)
        llmModel = Self.sanitizeASCIIIdentifier(llmModel)
        asrEndpoint = Self.sanitizeASCIIIdentifier(asrEndpoint)
        asrModel = Self.sanitizeASCIIIdentifier(asrModel)
        let newLLMTok = Self.sanitizeASCIIIdentifier(llmTokenInput)
        let newASRTok = Self.sanitizeASCIIIdentifier(asrTokenInput)

        if clearLLMToken {
            KeychainStore.delete(account: llmKeyAccount)
            llmTokenInput = ""
            hasSavedLLMToken = false
        } else if !newLLMTok.isEmpty {
            KeychainStore.save(account: llmKeyAccount, secret: newLLMTok)
            llmTokenInput = ""
            hasSavedLLMToken = true
        }

        if clearASRToken {
            KeychainStore.delete(account: asrKeyAccount)
            asrTokenInput = ""
            hasSavedASRToken = false
        } else if !newASRTok.isEmpty {
            KeychainStore.save(account: asrKeyAccount, secret: newASRTok)
            asrTokenInput = ""
            hasSavedASRToken = true
        }

        isSavingConfig = true
        configBanner = nil

        let effectiveLLMTok: String? = clearLLMToken ? nil : (newLLMTok.isEmpty ? nil : newLLMTok)
        let effectiveASRTok: String? = clearASRToken ? nil : (newASRTok.isEmpty ? nil : newASRTok)

        Task {
            let result = await SkydiveSessionClient.postRuntimeConfig(
                wsURL: parsedWSURL,
                llmBaseURL: llmBaseURL,
                llmModel: llmModel,
                llmToken: effectiveLLMTok,
                clearLLMToken: clearLLMToken,
                asrMode: asrMode,
                asrEndpoint: asrEndpoint,
                asrModel: asrModel,
                asrToken: effectiveASRTok,
                clearASRToken: clearASRToken
            )
            self.isSavingConfig = false
            switch result {
            case .success(let updated):
                self.llmBaseURL = updated.llmBaseURL
                self.llmModel = updated.llmModel
                self.asrMode = updated.asrMode
                self.asrEndpoint = updated.asrEndpoint
                self.asrModel = updated.asrModel
                self.hasSavedLLMToken = updated.llmHasToken
                self.hasSavedASRToken = updated.asrHasToken
                self.defaults.set(updated.llmBaseURL, forKey: "ms.saved.llmBaseURL")
                self.defaults.set(updated.llmModel, forKey: "ms.saved.llmModel")
                self.defaults.set(updated.asrMode, forKey: "ms.saved.asrMode")
                self.defaults.set(updated.asrEndpoint, forKey: "ms.saved.asrEndpoint")
                self.defaults.set(updated.asrModel, forKey: "ms.saved.asrModel")
                self.configBanner = "Saved & applied"
            case .failure(let err):
                self.configBanner = "Save failed: \(err.localizedDescription)"
            }
        }
    }

    /// The models this branch runs on: fills the URL and model fields (Save & Apply sends them).
    static let modelPresets: [(name: String, url: String, model: String)] = [
        ("Local Qwen4", "http://127.0.0.1:8101/v1", "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M"),
        ("Kimi Pro", "https://api.inco.ai/v1", "kimi-k3.1-pro:fast"),
        ("DeepSeek", "https://api.inco.ai/v1", "deepseek-v4.1-flash:fast"),
    ]

    func usePreset(_ name: String) {
        guard let preset = Self.modelPresets.first(where: { $0.name == name }) else { return }
        llmBaseURL = preset.url
        llmModel = preset.model
    }

    func toggleLive() {
        setLive(!liveEnabled)
    }

    func setLive(_ enabled: Bool) {
        liveEnabled = enabled
        session.setLive(enabled)
        if !enabled {
            isSpeaking = false
            micLevel = 0
        }
    }

    func submitDraft() {
        let text = draftText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        draftText = ""
        session.sendText(text)
    }

    func stopCurrentTask(scope: String = "user") {
        speaker.stop()
        session.sendStop(scope: scope)
        if scope == "escape" {
            liveEnabled = false
            isSpeaking = false
        }
    }

    func dismissBubble() {
        bubbleDismissWork?.cancel()
        bubble = nil
    }

    func rerunTask(_ task: TaskRecord) {
        session.sendTaskAction("task.activate", taskId: task.id)
    }

    func dismissTask(_ task: TaskRecord) {
        session.sendTaskAction("task.dismiss", taskId: task.id)
        if activeTask?.id == task.id {
            activeTask = nil
        }
    }

    func clearCompletedTasks() {
        tasks.removeAll { !$0.isActive }
    }

    func refreshPermissions() {
        hasScreenPermission = CGPreflightScreenCaptureAccess()
        hasAccessibilityPermission = AXIsProcessTrusted()
        hasMicPermission = AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
        screenCaptureBlocked = !hasScreenPermission || session.screenCapture.permissionDenied
        micCaptureBlocked = liveEnabled && (!hasMicPermission || session.micCapture.isDeliveringZeroSilence)
    }

    private func startPermissionWatchdog() {
        permissionTimer?.invalidate()
        permissionTimer = Timer.scheduledTimer(withTimeInterval: 2.5, repeats: true) { [weak self] _ in
            Task { @MainActor in
                self?.pollPermissionsAndRecover()
            }
        }
    }

    private func pollPermissionsAndRecover() {
        refreshPermissions()
        guard connection == .connected else { return }

        // Only auto-start ScreenCaptureKit when preflight says authorized AND it did not already fail with TCC -3801,
        // so macOS never repeatedly pops the system Screen Recording modal while the user is opening System Settings.
        if hasScreenPermission && !session.screenCapture.permissionDenied && !session.screenCapture.isCapturing &&
            Date().timeIntervalSince(lastScreenRetryAt) >= 4.0 {
            lastScreenRetryAt = Date()
            Task {
                await session.retryScreenCaptureIfNeeded()
                await MainActor.run { self.refreshPermissions() }
            }
        }
        if liveEnabled && hasMicPermission && !session.micCapture.isRunning {
            session.micCapture.start()
        }
    }

    func relaunchApp() {
        let bundlePath = Bundle.main.bundleURL.path
        shutdown()
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/bin/sh")
        proc.arguments = ["-c", "sleep 0.35 && /usr/bin/open -n \"$1\"", "--", bundlePath]
        try? proc.run()
        NSApp.terminate(nil)
    }

    func requestScreenPermission() {
        CGRequestScreenCaptureAccess()
        openPrivacyPane("Privacy_ScreenCapture")
    }

    func requestAccessibilityPermission() {
        let opts = [kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true] as CFDictionary
        _ = AXIsProcessTrustedWithOptions(opts)
        openPrivacyPane("Privacy_Accessibility")
    }

    func requestMicPermission() {
        AVCaptureDevice.requestAccess(for: .audio) { [weak self] _ in
            DispatchQueue.main.async { self?.refreshPermissions() }
        }
    }

    private func openPrivacyPane(_ anchor: String) {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?\(anchor)") {
            NSWorkspace.shared.open(url)
        }
    }

    private func wireHotkeys() {
        hotkeys.onToggleVoiceMute = { [weak self] in
            Task { @MainActor in
                guard let self, !self.pushToTalk else { return }
                self.toggleLive()
            }
        }
        hotkeys.talkKeyCode = talkKey == 0 ? nil : UInt16(talkKey)
        hotkeys.onTalkKey = { [weak self] down in
            Task { @MainActor in self?.talk(down) }
        }
        hotkeys.onToggleFloatingBar = { [weak self] in
            Task { @MainActor in self?.onToggleBarRequested?() }
        }
        hotkeys.onToggleDrawMode = { [weak self] in
            Task { @MainActor in self?.overlay.toggleDrawMode() }
        }
        hotkeys.onEscapePressed = { [weak self] isDouble in
            Task { @MainActor in
                guard let self else { return }
                if self.overlay.handlesEscape && !isDouble {
                    self.overlay.clearInk()
                }
                if self.activeTask != nil || self.phase == .working || isDouble {
                    self.stopCurrentTask(scope: isDouble ? "escape" : "user")
                }
            }
        }
    }

    private func presentBubble(_ newBubble: LiveBubble, autoDismissAfter seconds: Double?) {
        bubbleDismissWork?.cancel()
        bubble = newBubble
        if let seconds {
            let work = DispatchWorkItem { [weak self] in
                if self?.bubble?.id == newBubble.id {
                    self?.bubble = nil
                }
            }
            bubbleDismissWork = work
            DispatchQueue.main.asyncAfter(deadline: .now() + seconds, execute: work)
        }
    }
}

// MARK: - SkydiveSessionDelegate

extension MiniSkydiveViewModel: SkydiveSessionDelegate {
    nonisolated func sessionDidChangeConnection(_ status: ConnectionStatus, detail: String?) {
        Task { @MainActor in
            self.connection = status
            self.connectionNote = (status == .connected) ? nil : detail
            if status == .connected {
                await self.syncConfigFromBackend()
            }
        }
    }

    nonisolated func sessionDidUpdatePhase(_ phase: AgentPhase, label: String, detail: String?) {
        Task { @MainActor in
            self.phase = phase
            self.phaseLabel = detail?.isEmpty == false ? detail! : label
            self.phaseDetail = detail
        }
    }

    nonisolated func sessionDidChangeLiveState(_ on: Bool, provider: String?) {
        Task { @MainActor in
            self.liveEnabled = on
            if !on {
                self.isSpeaking = false
                self.micLevel = 0
            }
        }
    }

    nonisolated func sessionDidUpdateVoiceActivity(speaking: Bool) {
        Task { @MainActor in
            self.isSpeaking = speaking
            if speaking { self.speaker.stop() }  // the user talks over a reply: it stops
        }
    }

    nonisolated func sessionDidReceiveTranscript(_ text: String, final: Bool) {
        Task { @MainActor in
            let useCaption = self.routeRepliesToCaptions && text.count <= 140
            if useCaption {
                self.overlay.showCaption(text, ttlMs: final ? 4500 : nil, isTranscript: true)
            }
            self.presentBubble(
                LiveBubble(text: text, isTranscript: true, isFinal: final, usesScreenCaption: useCaption),
                autoDismissAfter: final ? 5.0 : nil
            )
        }
    }

    nonisolated func sessionDidReceiveReply(_ text: String) {
        Task { @MainActor in
            let useCaption = self.routeRepliesToCaptions && text.count <= 180
            if self.speakReplies { self.speaker.speak(text) }
            if useCaption {
                self.overlay.showCaption(text, ttlMs: 8000, isTranscript: false)
            }
            self.presentBubble(
                LiveBubble(text: text, isTranscript: false, isFinal: true, usesScreenCaption: useCaption),
                autoDismissAfter: text.count > 160 ? nil : 12.0
            )
        }
    }

    nonisolated func sessionDidReceiveInk(_ instruction: InkDrawInstruction) {
        Task { @MainActor in
            self.overlay.applyInk(instruction)
        }
    }

    nonisolated func sessionDidUpdateTask(_ task: TaskRecord) {
        Task { @MainActor in
            if let idx = self.tasks.firstIndex(where: { $0.id == task.id }) {
                self.tasks[idx] = task
            } else {
                self.tasks.insert(task, at: 0)
                if self.tasks.count > 60 {
                    self.tasks.removeLast(self.tasks.count - 60)
                }
            }
            if task.isActive {
                self.activeTask = task
            } else if self.activeTask?.id == task.id {
                self.activeTask = nil
            }
        }
    }

    nonisolated func sessionDidExecuteClick(atDisplayPoint point: CGPoint) {
        Task { @MainActor in
            self.overlay.showClickRipple(atDisplayPoint: point)
        }
    }

    nonisolated func sessionDidUpdateMicLevel(_ level: Float) {
        Task { @MainActor in
            self.micLevel = level
        }
    }

    nonisolated func sessionDidReceiveError(code: String, message: String) {
        Task { @MainActor in
            self.refreshPermissions()
            if code == "screen" || code == "mic" {
                // Keep the compact permission strip visible rather than spamming transient toast bubbles
                return
            }
            self.presentBubble(
                LiveBubble(text: "[\(code)] \(message)", isTranscript: false, isFinal: true, usesScreenCaption: false),
                autoDismissAfter: 9.0
            )
        }
    }
}
