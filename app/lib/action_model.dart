import 'package:flutter_edge_ai/flutter_edge_ai.dart';
import 'package:flutter_edge_ai_litertlm/flutter_edge_ai_litertlm.dart';

/// The actions the model may choose. Names must match the training data.
const appTools = [
  Tool(
    name: 'turn_on_flashlight',
    description: 'Turns the flashlight on.',
    parameters: {'type': 'OBJECT', 'properties': {}, 'required': []},
  ),
  Tool(
    name: 'turn_off_flashlight',
    description: 'Turns the flashlight off.',
    parameters: {'type': 'OBJECT', 'properties': {}, 'required': []},
  ),
  Tool(
    name: 'open_wifi_settings',
    description: 'Opens the Wi-Fi settings.',
    parameters: {'type': 'OBJECT', 'properties': {}, 'required': []},
  ),
  Tool(
    name: 'show_map',
    description: 'Shows a place on the map.',
    parameters: {
      'type': 'OBJECT',
      'properties': {
        'query': {'type': 'STRING', 'description': 'The place to show.'},
      },
      'required': ['query'],
    },
  ),
];

/// Loads the model and turns a sentence into an app action.
class ActionModel {
  ActionModel._(this._model);

  final InferenceModel _model;

  static Future<ActionModel> load() async {
    await FlutterEdgeAi.initialize(
      inferenceEngines: const [LiteRtLmEngine()],
    );
    await FlutterEdgeAi.installModel(
      modelType: ModelType.functionGemma,
      fileType: ModelFileType.litertlm,
    ).fromAsset('assets/model.litertlm').install();
    final model = await FlutterEdgeAi.getActiveModel(maxTokens: 1024);
    return ActionModel._(model);
  }

  /// Returns the call the model chose, or null if it answered with text.
  /// Check the name and arguments before you run anything.
  Future<FunctionCallResponse?> ask(String text) async {
    final chat = await _model.openChat(
      tools: appTools,
      supportsFunctionCalls: true,
      systemInstruction:
          'You are a model that can do function calling with the following functions',
      topK: 1,
      maxOutputTokens: 128,
    );
    try {
      await chat.addQueryChunk(Message.text(text: text, isUser: true));
      final reply = await chat.generateChatResponse();
      return switch (reply) {
        FunctionCallResponse() => reply,
        ParallelFunctionCallResponse(:final calls) => calls.firstOrNull,
        _ => null,
      };
    } finally {
      await chat.close();
    }
  }

  Future<void> close() => _model.close();
}
