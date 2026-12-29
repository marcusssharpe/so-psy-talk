The small AI behind "Ask AI for shared interests". It runs on the phone of whoever taps the button; nothing is sent to a service.
- minilm.onnx, vocab.txt: all-MiniLM-L6-v2 (sentence-transformers), 8-bit, Apache-2.0
- ort*: onnxruntime-web (Microsoft), MIT
- shared.js: compares what different people said and returns the closest pair in meaning

The ears and voice of the talk page. They also run on each person's phone; the sound isn't sent to a service.
- sound.js: turns speech into text and text into speech, in a worker
- hear-*.onnx, hear-words.json: Moonshine tiny, English (Useful Sensors), MIT; words list from llama-tokenizer-js, MIT
- voice.onnx, voice.json: Piper "joe" medium, 8-bit; dataset CC0
- phonemizer.js: phonemizer 1.2.1, Apache-2.0, which contains eSpeak NG, GPL-3.0. Check this license before using it in a commercial product
