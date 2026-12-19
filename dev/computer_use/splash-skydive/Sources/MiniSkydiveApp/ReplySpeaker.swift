import AVFoundation
import Foundation

/// Speaks the model's replies aloud (the "Speak replies" setting): Splash Omni's Qwen3-TTS
/// over HTTP, or the system voice when that server is not up. One reply at a time, in order;
/// `stop()` (the user speaks, or stops the task) silences it at once and drops what is queued.
@MainActor
final class ReplySpeaker: NSObject, AVAudioPlayerDelegate, AVSpeechSynthesizerDelegate {
    static let defaultEndpoint = "http://127.0.0.1:8179/v1/audio/speech"
    static let model = "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit"
    static let voices = ["ryan", "aiden", "serena", "vivian"]

    var endpoint = ReplySpeaker.defaultEndpoint
    var voice = "ryan"
    /// Called when speech starts and when it has all ended.
    var onSpeakingChanged: ((Bool) -> Void)?

    private var queue: [String] = []
    private var busy = false
    private var generation = 0
    private var player: AVAudioPlayer?
    private let system = AVSpeechSynthesizer()

    override init() {
        super.init()
        system.delegate = self
    }

    func speak(_ text: String) {
        let clean = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty else { return }
        queue.append(String(clean.prefix(600)))
        if !busy { next() }
    }

    func stop() {
        generation += 1
        queue.removeAll()
        player?.stop()
        player = nil
        if system.isSpeaking { system.stopSpeaking(at: .immediate) }
        if busy {
            busy = false
            onSpeakingChanged?(false)
        }
    }

    private func next() {
        guard !queue.isEmpty else {
            if busy {
                busy = false
                onSpeakingChanged?(false)
            }
            return
        }
        let text = queue.removeFirst()
        if !busy {
            busy = true
            onSpeakingChanged?(true)
        }
        let mine = generation
        Task {
            let audio = await self.synthesize(text)
            guard mine == self.generation else { return }
            if let audio, let made = try? AVAudioPlayer(data: audio) {
                made.delegate = self
                self.player = made
                made.play()
            } else {
                self.system.speak(AVSpeechUtterance(string: text))
            }
        }
    }

    private func synthesize(_ text: String) async -> Data? {
        guard let url = URL(string: endpoint) else { return nil }
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.timeoutInterval = 20
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let body: [String: Any] = [
            "model": Self.model, "input": text, "voice": voice,
            "response_format": "wav", "temperature": 0.3,
        ]
        request.httpBody = try? JSONSerialization.data(withJSONObject: body)
        guard let (data, response) = try? await URLSession.shared.data(for: request),
              (response as? HTTPURLResponse)?.statusCode == 200, data.count > 1000 else {
            return nil
        }
        return data
    }

    nonisolated func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) {
        Task { @MainActor in
            self.player = nil
            self.next()
        }
    }

    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        Task { @MainActor in self.next() }
    }
}
