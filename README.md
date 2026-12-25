# On-device app actions with Flutter

Teach a small AI model to turn a sentence into an app action, then run it on the phone, offline.

```
"Where is Pune"  ->  show_map(query: "Pune")
```

| Step | What | File |
| --- | --- | --- |
| 1. Model | [google/functiongemma-270m-it](https://huggingface.co/google/functiongemma-270m-it) | |
| 2. Data | [google/mobile-actions](https://huggingface.co/datasets/google/mobile-actions) | |
| 3. Train | Fine-tune on the reply only | `python/train.py` |
| 4. Shrink and convert | 8-bit `.litertlm` file | `python/convert.sh` |
| 5. Run | Flutter app with [flutter_edge_ai](https://pub.dev/packages/flutter_edge_ai) | `app/` |

## Test everything without a GPU or an account

This trains a very small stand-in model on made-up samples, converts it and checks its answers.
It takes about 5 minutes on a normal CPU.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r python/requirements.txt
bash python/smoke_test.sh
```

## Train the real model

You need a GPU. Google's own notebook quotes about 60 minutes on an A100.
First accept the Gemma licence on the model page, then:

```bash
hf auth login
cd python
python train.py --output my-model
bash convert.sh ./my-model ./out
```

## Run the Flutter app

You need Flutter 3.47 or newer. On Android you need an arm64 phone and `minSdk 30`.

```bash
cp python/smoke/out/model.litertlm app/assets/   # or python/out/model.litertlm
cd app
flutter create --platforms=android,ios --project-name on_device_actions .
# android/app/build.gradle.kts: set minSdk = 30
flutter run
```

The tools in `app/lib/action_model.dart` match the small test model.
If you train on `google/mobile-actions`, change them to match that data.
The app shows the action the model chose. It does not run it: check the name and arguments first, then connect your own code.

## Two problems we hit, and the fix

**1. Conversion succeeds, but the model fails in the app.**
Without `--litert_lm_model_type_override=function_gemma`, the file is marked as a normal Gemma 3 model.
There is no error while converting. At run time a chat with a developer message fails with
`Conversation roles must alternate user/assistant`.

**2. Good in Python, weak after conversion.**
By default the runtime builds the prompt in a different order from the training template.
The template also adds `,enum:[]` in Python but not in the runtime.
We bundle the template with `--use_jinja_template=True` and remove that text before training.

Results on 47 held-out samples, small test model:

| Setup | Correct |
| --- | --- |
| Before the fixes, after conversion | 22 / 47 |
| After the fixes, after conversion | 43 / 47 |

The small model starts from random weights, so its score depends on the start: our runs with the fixes gave 35 to 45 out of 47. The test now uses a fixed start.
A real 270M model may be less sensitive to these problems.
In our test, 8-bit and full-precision files gave the same score.

## What is tested

GitHub Actions runs the small-model test, then loads that file inside the Flutter app on Linux,
checks the function calls, and builds the Android app. The full 270M training is not part of the tests.

## Licences

The code is under the MIT licence. The Gemma model has its own
[terms](https://ai.google.dev/gemma/terms), and the dataset is CC BY 4.0. Neither is included here.
