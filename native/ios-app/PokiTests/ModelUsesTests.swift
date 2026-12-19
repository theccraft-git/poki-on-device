@testable import Poki
import XCTest
import SwiftUI
import UIKit
import MLXLMCommon

/// The Models page's pickers and the providers' tick lists.
@MainActor
final class ModelUsesTests: XCTestCase {
    private var defaultsSnapshot: DefaultsSnapshot?
    private let keys = [
        "custom.providers", "chat.customProvider", "chat.provider", "chat.model.custom", "models.enabled.custom",
        "models.enabled.openai", "models.listed.openai", "decisions.offered.openai", "decisions.offered.custom",
        "senses.model", "chat.localModel", "local.offered.chat", "local.offered.senses", "local.offered.decision", "quickFixes.choice",
        "quickFixes.account.provider", "quickFixes.account.model",
    ]

    override func setUp() {
        super.setUp()
        defaultsSnapshot = DefaultsSnapshot(keys: keys, clear: true)
    }

    override func tearDown() {
        for provider in CustomProviders.all { CustomProviders.remove(provider.id) }
        defaultsSnapshot?.restore()
        defaultsSnapshot = nil
        super.tearDown()
    }

    func testRecommendedModelsAreTheEverydayOnes() {
        XCTAssertTrue(ModelCatalog.recommended("gpt-6.1-terra"))
        XCTAssertTrue(ModelCatalog.recommended("anthropic/claude-sonnet-5.5"))
        XCTAssertTrue(ModelCatalog.recommended(CustomProviders.choiceID(UUID(), "google/gemini-3.8-flash")))
        XCTAssertFalse(ModelCatalog.recommended("gpt-6.1-sol"))
        XCTAssertFalse(ModelCatalog.recommended("gemini-3.8-flash-preview"))
        XCTAssertFalse(ModelCatalog.recommended("claude-haiku-5-5-20261101"))
    }

    func testListedRecommendedModelsStartTicked() {
        UserDefaults.standard.set(["gpt-6.1-terra-mini", "gpt-6.1-sol"], forKey: "models.listed.openai")
        let on = ModelCatalog.enabled(.openai)
        XCTAssertTrue(on.contains("gpt-6.1-terra"))
        XCTAssertTrue(on.contains("gpt-6.1-terra-mini"))
        XCTAssertFalse(on.contains("gpt-6.1-sol"))
    }

    func testChatPickerHasOneSectionPerCustomProvider() throws {
        let first = CustomProviders.upsert(CustomProvider(name: "One", endpoints: [CustomEndpoint(url: "https://one.test/v1")], model: "a"))
        let second = CustomProviders.upsert(CustomProvider(name: "Two", endpoints: [CustomEndpoint(url: "https://two.test/v1")], model: "b"))
        let groups = ModelPicks.groups(.chat).filter { $0.id.hasPrefix("custom.") }
        XCTAssertEqual(groups.map(\.name), ["One", "Two"])
        XCTAssertEqual(groups.map { $0.items.map(\.name) }, [["a"], ["b"]])

        ModelPicks.pick(.account(.custom, CustomProviders.choiceID(second.id, "b")), for: .chat)
        XCTAssertEqual(ModelKeys.selectedProvider, .custom)
        XCTAssertEqual(CustomProviders.current?.id, second.id)
        XCTAssertEqual(ModelPicks.current(.chat), .account(.custom, CustomProviders.choiceID(second.id, "b")))
        XCTAssertNotEqual(first.id, second.id)
    }

    func testChatCanSelectAnOnDeviceModelWithoutAnAccountKey() throws {
        let fixture = try IsolatedTestStorage()
        defer { XCTAssertNoThrow(try fixture.tearDown()) }
        let storage = fixture.storage
        ModelPicks.pick(.local(.downloaded("qwen35")), for: .chat, storage: storage)

        XCTAssertTrue(ModelPicks.hasLocalChatSelection(in: storage))
        XCTAssertEqual(ModelPicks.current(.chat, storage: storage), .local(.downloaded("qwen35")))
        XCTAssertFalse(ModelKeys.hasUsableKey(in: storage))

        ModelKeys.choose(.openai, model: "gpt-6.1-terra", in: storage)
        XCTAssertFalse(ModelPicks.hasLocalChatSelection(in: storage))
    }

    func testSensesOffersOnlyLocalModels() {
        XCTAssertTrue(ModelPicks.groups(.senses).allSatisfy { $0.id == "local" })
        XCTAssertFalse(ProviderRef.account(.openai).uses.contains(.senses))
        XCTAssertEqual(ProviderRef.local.uses, [.chat, .decision, .senses])
        SensesLocalModel.set(nil)
        XCTAssertNil(SensesLocalModel.current)
        XCTAssertEqual(ModelPicks.current(.senses), .off)
    }

    func testLocalIsAlwaysListedFirst() {
        XCTAssertEqual(ProviderRef.all.first, .local)
    }

    func testChatGPTLiveVoiceFollowsTheSignedInChatAccountWithoutAVoicePicker() throws {
        let fixture = try IsolatedTestStorage()
        defer { XCTAssertNoThrow(try fixture.tearDown()) }
        let storage = fixture.storage
        fixture.defaults.set(ModelProvider.chatgpt.rawValue, forKey: "chat.provider")
        XCTAssertEqual(ModelAccounts.chatGPTVoiceStatus(storage: storage), .signInAgain)

        try fixture.seedCodexCredential()
        XCTAssertEqual(ModelAccounts.chatGPTVoiceStatus(storage: storage), .active)

        fixture.defaults.set(ModelProvider.openai.rawValue, forKey: "chat.provider")
        XCTAssertEqual(ModelAccounts.chatGPTVoiceStatus(storage: storage), .off)
        XCTAssertFalse(ProviderRef.account(.chatgpt).uses.contains(.voice))
    }

    /// Custom decisions were retired when custom providers gained their own pages.
    /// A persisted selection must agree with the executor, which cannot run it.
    func testRetiredCustomDecisionSelectionReadsAsOff() {
        let custom = CustomProviders.upsert(CustomProvider(name: "One", endpoints: [CustomEndpoint(url: "https://one.test/v1")], model: "fast-flash"))
        let id = CustomProviders.choiceID(custom.id, "fast-flash")
        QuickFixes.pickAccount(.custom, model: id)
        XCTAssertNil(QuickFixes.decider)
        XCTAssertEqual(ModelPicks.current(.decision), .off)
        XCTAssertNil(ModelPicks.name(.decision))
        XCTAssertFalse(ModelPicks.groups(.decision).contains { $0.id == ProviderRef.custom(custom.id).id })
    }
    func testSupportedDecisionSelectionAndOff() {
        ModelPicks.pick(.account(.openai, AccountDecisions.luna), for: .decision)
        XCTAssertEqual(ModelPicks.current(.decision), .account(.openai, AccountDecisions.luna))
        XCTAssertTrue(AccountDecisions.canDecide(.openai))
        DecisionOffers.set(AccountDecisions.luna, on: false, for: .openai)
        XCTAssertEqual(ModelPicks.current(.decision), .off)
    }

    func testOnDeviceChatContextKeepsCurrentInstructionAndRecentToolTurns() throws {
        let history = [
            OnDeviceChatMessage(role: .user, content: "Old request"),
            OnDeviceChatMessage(role: .assistant, content: "", toolCalls: [ToolCall(id: "old", name: "look", arguments: "{}")]),
            OnDeviceChatMessage(role: .tool, content: "old accessibility tree \(String(repeating: "x", count: 3000))",
                                toolCallID: "old", toolName: "look"),
            OnDeviceChatMessage(role: .user, content: "Current task"),
            OnDeviceChatMessage(role: .assistant, content: "", toolCalls: [ToolCall(id: "one", name: "look", arguments: "{}")]),
            OnDeviceChatMessage(role: .tool, content: "first screen \(String(repeating: "a", count: 3000))",
                                toolCallID: "one", toolName: "look"),
            OnDeviceChatMessage(role: .assistant, content: "", toolCalls: [ToolCall(id: "two", name: "look", arguments: "{}")]),
            OnDeviceChatMessage(role: .tool, content: "second screen", toolCallID: "two", toolName: "look"),
            OnDeviceChatMessage(role: .assistant, content: "", toolCalls: [ToolCall(id: "three", name: "look", arguments: "{}")]),
            OnDeviceChatMessage(role: .tool, content: "third screen", toolCallID: "three", toolName: "look"),
        ]

        let context = OnDeviceChatContext.pruned(history, instructions: "Keep these system instructions.")

        XCTAssertEqual(context.instructions, "Keep these system instructions.")
        XCTAssertEqual(context.messages.filter { $0.role == .user }.map(\.content), ["Current task"])
        XCTAssertEqual(context.messages.filter { $0.role == .assistant }.count, 3)
        XCTAssertFalse(context.messages.contains { $0.toolCallID == "old" })
        let largeResult = try XCTUnwrap(context.messages.first { $0.toolCallID == "one" })
        XCTAssertLessThanOrEqual(largeResult.content.count, 2400)
        XCTAssertTrue(largeResult.content.contains("Older screen details omitted"))
    }

    func testAppleChatContextKeepsOnlyTheLatestToolTurn() {
        let history = [
            OnDeviceChatMessage(role: .user, content: "Current task"),
            OnDeviceChatMessage(role: .assistant, content: "", toolCalls: [ToolCall(id: "old", name: "look", arguments: "{}")]),
            OnDeviceChatMessage(role: .tool, content: "Old screen", toolCallID: "old", toolName: "look"),
            OnDeviceChatMessage(role: .assistant, content: "", toolCalls: [ToolCall(id: "latest", name: "look", arguments: "{}")]),
            OnDeviceChatMessage(role: .tool, content: "Latest screen", toolCallID: "latest", toolName: "look"),
        ]

        let context = OnDeviceChatContext.forApple(history, instructions: "Keep these system instructions.")

        XCTAssertEqual(context.instructions, "Keep these system instructions.")
        XCTAssertEqual(context.messages.filter { $0.role == .user }.map(\.content), ["Current task"])
        XCTAssertEqual(context.messages.filter { $0.role == .assistant }.flatMap { $0.toolCalls.map(\.id) }, ["latest"])
        XCTAssertEqual(context.messages.filter { $0.role == .tool }.map(\.content), ["Latest screen"])
    }

    func testMLXToolSchemaValuesAreConvertedForJinja() throws {
        let converted = BacktapeModel.jinjaValue(.object([
            "type": .string("object"),
            "properties": .object(["query": .object(["type": .string("string")])]),
            "required": .array([.string("query")]),
            "enabled": .bool(true),
        ]))

        let data = try JSONSerialization.data(withJSONObject: converted)
        let schema = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(schema["type"] as? String, "object")
        XCTAssertEqual((schema["properties"] as? [String: [String: String]])?["query"]?["type"], "string")
        XCTAssertEqual(schema["required"] as? [String], ["query"])
        XCTAssertEqual(schema["enabled"] as? Bool, true)

        let nullValue = BacktapeModel.jinjaValue(.null)
        let nullMirror = Mirror(reflecting: nullValue)
        XCTAssertEqual(nullMirror.displayStyle, .optional)
        XCTAssertTrue(nullMirror.children.isEmpty)
    }

    /// Native Settings row with a persisted selection from before custom decisions were retired.
    func testRetiredDecisionPickerScreenshots() async throws {
        let custom = CustomProviders.upsert(CustomProvider(name: "Example Service", endpoints: [CustomEndpoint(url: "https://example.test/v1")], model: "example-model"))
        QuickFixes.pickAccount(.custom, model: CustomProviders.choiceID(custom.id, "example-model"))
        try await attachLightAndDarkScreenshots(prefix: "retired-decision") {
            NavigationStack {
                Form { ModelUsePicker(use: .decision, version: ModelKeys.saved) }
                    .navigationTitle("Models")
            }
        }
    }

    func testProviderCapabilitiesMatchSupportedDecisions() {
        XCTAssertEqual(AddAccount.capabilities(.custom), AppLocalization.text(LocalizedStringResource("Chat and voice")))
        XCTAssertEqual(AddAccount.capabilities(.openai), AppLocalization.text(LocalizedStringResource("Chat, voice and decisions")))
        XCTAssertEqual(AddAccount.capabilities(.anthropic), AppLocalization.text(LocalizedStringResource("Chat and decisions")))
    }

    func testAddProviderScreenshots() async throws {
        try await attachLightAndDarkScreenshots(prefix: "provider-capabilities") {
            AddAccount()
        }
    }

    private func attachLightAndDarkScreenshots<V: View>(prefix: String, @ViewBuilder content: () -> V) async throws {
        let host = TestWindowHost()
        defer { host.hide() }
        for style in [UIUserInterfaceStyle.light, .dark] {
            let window = try host.show(content(), style: style, accessibilityEnabled: false)
            try await Task.sleep(for: .milliseconds(300))
            let attachment = XCTAttachment(image: TestWindowHost.renderImage(of: window))
            attachment.name = "\(prefix)-" + (style == .dark ? "dark" : "light")
            attachment.lifetime = .keepAlways
            add(attachment)
        }
    }
}
