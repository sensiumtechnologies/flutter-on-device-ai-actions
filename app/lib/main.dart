import 'package:flutter/material.dart';

import 'action_model.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const DemoApp());
}

class DemoApp extends StatelessWidget {
  const DemoApp({super.key, this.load = ActionModel.load});

  final Future<ActionModel> Function() load;

  @override
  Widget build(BuildContext context) => MaterialApp(
    title: 'On-device actions',
    theme: ThemeData(colorSchemeSeed: const Color(0xFF2440F5)),
    home: ActionPage(load: load),
  );
}

class ActionPage extends StatefulWidget {
  const ActionPage({super.key, required this.load});

  final Future<ActionModel> Function() load;

  @override
  State<ActionPage> createState() => _ActionPageState();
}

class _ActionPageState extends State<ActionPage> {
  final _input = TextEditingController(text: 'Turn on the flashlight');
  ActionModel? _model;
  String _status = 'Loading the model...';
  bool _busy = true;

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    try {
      final model = await widget.load();
      if (!mounted) {
        await model.close();
        return;
      }
      setState(() {
        _model = model;
        _status = 'Ready. This works offline.';
        _busy = false;
      });
    } catch (e) {
      if (mounted) setState(() => _status = 'Could not load the model: $e');
    }
  }

  Future<void> _ask() async {
    setState(() => _busy = true);
    String status;
    try {
      final call = await _model!.ask(_input.text);
      // A real app would check the call here, then run it.
      status = call == null
          ? 'No action found'
          : 'Action: ${call.name}\nArguments: ${call.args}';
    } catch (e) {
      status = 'Error: $e';
    }
    if (mounted) {
      setState(() {
        _status = status;
        _busy = false;
      });
    }
  }

  @override
  void dispose() {
    _input.dispose();
    _model?.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => Scaffold(
    appBar: AppBar(title: const Text('On-device actions')),
    body: Padding(
      padding: const EdgeInsets.all(16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        spacing: 16,
        children: [
          TextField(
            controller: _input,
            decoration: const InputDecoration(
              labelText: 'What should the app do?',
              border: OutlineInputBorder(),
            ),
          ),
          FilledButton(
            onPressed: _busy ? null : _ask,
            child: const Text('Find action'),
          ),
          Text(_status, key: const Key('status')),
        ],
      ),
    ),
  );
}
