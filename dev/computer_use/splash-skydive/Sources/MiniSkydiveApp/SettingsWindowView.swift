import AppKit
import MiniSkydiveKit
import SwiftUI

struct SettingsWindowView: View {
    @ObservedObject var vm: MiniSkydiveViewModel

    enum SectionTab: String, CaseIterable, Identifiable {
        case api = "API & Model"
        case general = "General"
        case permissions = "Permissions"
        case shortcuts = "Shortcuts"

        var id: String { rawValue }
        var icon: (String, Color) {
            switch self {
            case .api: return ("key.horizontal.fill", MSDesign.coral)
            case .general: return ("gearshape.fill", MSDesign.ink2)
            case .permissions: return ("lock.fill", MSDesign.emerald)
            case .shortcuts: return ("command", MSDesign.ink2)
            }
        }
    }

    @State private var selectedTab: SectionTab? = .api

    var body: some View {
        NavigationSplitView {
            List(SectionTab.allCases, selection: $selectedTab) { tab in
                Label {
                    Text(tab.rawValue).font(.system(size: 13))
                } icon: {
                    Image(systemName: tab.icon.0)
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(.white)
                        .frame(width: 20, height: 20)
                        .background(RoundedRectangle(cornerRadius: 5).fill(tab.icon.1.opacity(0.85)))
                }
                .tag(tab)
            }
            .navigationSplitViewColumnWidth(170)
        } detail: {
            Group {
                switch selectedTab ?? .api {
                case .api: apiTab
                case .general: generalTab
                case .permissions: permissionsTab
                case .shortcuts: shortcutsTab
                }
            }
            .formStyle(.grouped)
            .toggleStyle(IndigoSwitchStyle())
        }
        .tint(MSDesign.indigo)
        .frame(width: 680, height: 500)
        .onAppear {
            vm.refreshPermissions()
            Task { await vm.syncConfigFromBackend() }
        }
    }

    private var apiTab: some View {
        Form {
            Section("Vision Reasoning LLM (OpenAI-Compatible)") {
                HStack {
                    Text("Preset")
                    Spacer()
                    ForEach(MiniSkydiveViewModel.modelPresets, id: \.name) { preset in
                        Button(preset.name) { vm.usePreset(preset.name) }
                    }
                }
                TextField("API Base URL", text: $vm.llmBaseURL)
                    .font(.system(.body, design: .monospaced))
                TextField("Vision Model", text: $vm.llmModel)
                    .font(.system(.body, design: .monospaced))
                HStack {
                    SecureField(
                        vm.hasSavedLLMToken ? "Saved (enter to replace)" : "API Key (sk-...)",
                        text: $vm.llmTokenInput
                    )
                    .font(.system(.body, design: .monospaced))
                    if vm.hasSavedLLMToken {
                        Button("Clear") { vm.applyConfig(clearLLMToken: true) }
                    }
                }
            }

            Section("Speech Recognition") {
                Picker("Engine", selection: $vm.asrMode) {
                    Text("Built-in SenseVoice").tag("local")
                    Text("Splash Omni / API").tag("http")
                }
                .pickerStyle(.segmented)

                if vm.asrMode == "local" {
                    Text("On-device speech recognition — works offline with no API key required.")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                } else {
                    TextField("ASR Endpoint", text: $vm.asrEndpoint)
                        .font(.system(.body, design: .monospaced))
                    TextField("ASR Model", text: $vm.asrModel)
                        .font(.system(.body, design: .monospaced))
                    HStack {
                        SecureField(
                            vm.hasSavedASRToken ? "Saved (enter to replace)" : "API Key",
                            text: $vm.asrTokenInput
                        )
                        .font(.system(.body, design: .monospaced))
                        if vm.hasSavedASRToken {
                            Button("Clear") { vm.applyConfig(clearASRToken: true) }
                        }
                    }
                }
            }

            Section {
                HStack {
                    if let banner = vm.configBanner {
                        Text(banner)
                            .foregroundStyle(banner.hasPrefix("Saved") ? MSDesign.emerald : MSDesign.rose)
                    }
                    Spacer()
                    Button(vm.isSavingConfig ? "Applying…" : "Save & Apply") {
                        vm.applyConfig()
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(MSDesign.coral)
                    .disabled(vm.isSavingConfig)
                }
            }
        }
    }

    private var generalTab: some View {
        Form {
            Section("Runtime Connection") {
                TextField("Backend WebSocket URL", text: $vm.brainWSURL)
                    .font(.system(.body, design: .monospaced))
                HStack {
                    Text("Status: \(vm.connection.rawValue.capitalized)")
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button("Reconnect") { vm.bootAndConnect() }
                }
            }

            Section("Control Target (Desktop & Phone)") {
                Picker("Target Device", selection: Binding(
                    get: { vm.deviceTarget },
                    set: { vm.applyDeviceTarget(target: $0) }
                )) {
                    Text("macOS Desktop").tag("auto")
                    Text("Android Phone (ADB)").tag("android")
                }
                .pickerStyle(.segmented)

                if vm.deviceTarget == "android" {
                    HStack {
                        TextField("ADB Serial (blank = auto first USB/Wi-Fi phone)", text: $vm.adbSerial)
                            .font(.system(.body, design: .monospaced))
                            .onSubmit { vm.applyDeviceTarget() }
                        Button("Refresh ADB") {
                            Task { await vm.syncDeviceFromBackend(scanADB: true) }
                        }
                        Button("Open Live Phone Mirror") {
                            vm.openPhoneConsole()
                        }
                        .buttonStyle(.borderedProminent)
                    .tint(MSDesign.coral)
                    }
                    if !vm.adbDevices.isEmpty {
                        Text("Detected ADB devices: \(vm.adbDevices.joined(separator: ", "))")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    } else {
                        Text("Connect an Android phone with USB Debugging enabled (or `adb connect <ip>:5555`). Speak into your Mac mic to control the phone.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
            }

            Section("Behavior") {
                Toggle("Allow desktop control (Drive mode)", isOn: $vm.driveMode)
                Toggle("Route short replies & transcripts to bottom captions", isOn: $vm.routeRepliesToCaptions)
                Toggle("Let model see Splash Skydive's own windows", isOn: $vm.letModelSeeOwnWindow)
            }

            Section("Bar") {
                Picker("On launch", selection: $vm.startCollapsed) {
                    Text("Expanded").tag(false)
                    Text("Collapsed").tag(true)
                }
                .pickerStyle(.segmented)
                Text("Collapsed shows only the status box and one-line replies; the arrow on the bar opens the text input and the settings buttons. Drag the bar by its grip.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }

            Section("Microphone") {
                Picker("Listen", selection: $vm.pushToTalk) {
                    Text("Always (open microphone)").tag(false)
                    Text("Only while held (push-to-talk)").tag(true)
                }
                .pickerStyle(.segmented)
                Picker("Key to hold", selection: $vm.talkKey) {
                    ForEach(MiniSkydiveViewModel.talkKeys, id: \.code) { Text($0.name).tag($0.code) }
                }
                .disabled(!vm.pushToTalk)
                Text("With push-to-talk, hold the status box on the bar with the mouse, or hold the key, speak, and let go. Nothing else the microphone picks up is heard.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }

            Section("Whose voice") {
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(vm.voiceCalibrating ? "Listening for your sentence…"
                             : vm.voiceCalibrated ? "Calibrated to your voice" : "Not calibrated: every voice is heard")
                        Text("Say one sentence from where you sit. Voices much quieter than yours (other people, a video, a call across the room) are then ignored.")
                            .font(.callout)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    if vm.voiceCalibrated {
                        Button("Reset") { vm.resetVoiceCalibration() }
                    }
                    Button(vm.voiceCalibrated ? "Recalibrate" : "Calibrate") { vm.calibrateVoice() }
                        .buttonStyle(.borderedProminent)
                        .tint(MSDesign.coral)
                        .disabled(vm.voiceCalibrating || vm.connection != .connected)
                }
            }

            Section("Voice") {
                Toggle("Speak replies aloud (as well as showing them)", isOn: $vm.speakReplies)
                Picker("Voice", selection: $vm.replyVoice) {
                    ForEach(ReplySpeaker.voices, id: \.self) { Text($0.capitalized).tag($0) }
                }
                .disabled(!vm.speakReplies)
                Text("Spoken by Splash Omni (port 8179), or the system voice when it is not running. Start talking and the reply stops.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }
        }
    }

    private var permissionsTab: some View {
        Form {
            Section("macOS Privacy & Security") {
                permissionRow(
                    title: "Screen Recording",
                    detail: "Required for live vision context and proactive screen watch.",
                    granted: vm.hasScreenPermission,
                    action: { vm.requestScreenPermission() }
                )
                permissionRow(
                    title: "Accessibility",
                    detail: "Required to click, type, scroll, and execute shortcuts on macOS.",
                    granted: vm.hasAccessibilityPermission,
                    action: { vm.requestAccessibilityPermission() }
                )
                permissionRow(
                    title: "Microphone",
                    detail: "Required for 7×24 real-time streaming voice input.",
                    granted: vm.hasMicPermission,
                    action: { vm.requestMicPermission() }
                )
            }

            Section {
                Button("Refresh Permission Status") {
                    vm.refreshPermissions()
                }
            }
        }
    }

    private func permissionRow(title: String, detail: String, granted: Bool, action: @escaping () -> Void) -> some View {
        HStack {
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.headline)
                Text(detail).font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            if granted {
                Label("Granted", systemImage: "checkmark.circle.fill")
                    .foregroundStyle(MSDesign.emerald)
            } else {
                Button("Grant…", action: action)
                    .buttonStyle(.borderedProminent)
                    .tint(MSDesign.coral)
            }
        }
    }

    private var shortcutsTab: some View {
        Form {
            Section("Global Shortcuts") {
                shortcutRow("⌃Space", "Mute / resume 7×24 live voice listening")
                shortcutRow("⌥Space", "Show or hide the Floating Companion Bar")
                shortcutRow("⌥D", "Toggle interactive Metal screen drawing mode")
                shortcutRow("Esc", "Clear screen ink / stop the current task")
                shortcutRow("Esc × 2", "Pause 7×24 voice & screen watch immediately")
            }
        }
    }

    private func shortcutRow(_ keys: String, _ desc: String) -> some View {
        HStack {
            Text(keys)
                .font(.system(.body, design: .monospaced).weight(.semibold))
                .frame(width: 90, alignment: .leading)
            Text(desc)
                .foregroundStyle(.secondary)
        }
    }
}
