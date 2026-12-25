import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:on_device_actions/action_model.dart';

/// Loads the real .litertlm file and checks the function calls it makes.
void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  test('turns sentences into app actions', () async {
    final model = await ActionModel.load();
    addTearDown(model.close);

    final light = await model.ask('Turn on the flashlight');
    expect(light?.name, 'turn_on_flashlight');

    final wifi = await model.ask('Open wifi settings');
    expect(wifi?.name, 'open_wifi_settings');

    final map = await model.ask('Where is Pune');
    expect(map?.name, 'show_map');
    expect(map?.args, {'query': 'Pune'});
  }, timeout: const Timeout(Duration(minutes: 5)));
}
