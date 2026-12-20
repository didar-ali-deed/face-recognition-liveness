# Face Recognition and Liveness Detection API

A Python computer-vision project that combines face detection, face embeddings, identity matching, and presentation-attack detection (liveness) in a Flask API. The repository also includes a webcam demonstration, a labelled facebank workflow, a test client, and an adapter for extracting a face image from an e-passport DG2 data group.

> **Scope and safety:** This is an engineering/research prototype, not a certified biometric system or production KYC service. The presence of API authentication, thresholds, tests, and a container image does not establish biometric accuracy, spoof resistance, fairness, or regulatory compliance. Do not use its scores as the sole basis for identity, employment, financial, immigration, or access decisions.

## Capabilities

| Component | Implementation |
|---|---|
| Face detection | MTCNN-based face detection |
| Face embeddings | InceptionResNetV1 model associated with VGGFace2 |
| Identity lookup | Embedding comparison against a labelled facebank |
| Liveness / PAD | DeepPixBiS and MiniFASNetV2 model paths |
| HTTP API | Flask with Waitress deployment option |
| API access control | API-key header on protected routes |
| Request controls | Configurable content-size and rate limits |
| Passport integration | DG2 image extraction helper |
| Demo tooling | Webcam test and command-line API client |

The code combines distinct tasks: face detection finds a face region, face recognition compares identity embeddings, and liveness analysis estimates whether an input resembles a live capture rather than a presentation attack. A high score from one task does not prove the others passed.

## Architecture

The repository separates the core computer-vision utilities, service endpoints, and client/demo tools:

```text
.
├── facetools/
│   ├── face_detection.py
│   ├── face_recognition.py
│   └── liveness_detection.py
├── app/
│   ├── app.py
│   ├── client.py
│   └── dg2_decoder.py
├── create_facebank.py
├── webcam_test.py
├── data/
│   ├── checkpoints/
│   ├── images/
│   └── facebank.csv
├── requirements.txt
└── README.md
```

Exact local paths and optional files can vary by configuration. Keep model checkpoints, face images, facebank data, API keys, and any personal information out of public commits.

## Requirements

- Python 3.10 or a version supported by the pinned project dependencies.
- A webcam for the interactive local demo.
- Model checkpoint files for the enabled inference backends.
- CPU is suitable for basic experimentation; GPU availability may improve inference speed depending on the installed runtime and model provider.

## Installation

Install the project package and dependencies from the repository root:

```bash
git clone https://github.com/didar-ali-deed/face-recognition-liveness.git
cd face-recognition-liveness
python -m venv .venv
```

Activate the environment.

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install -r requirements.txt
```

Review the model/provider requirements before installing optional inference runtimes. The precise model files and their licenses are separate from the Python package dependencies.

## Model checkpoints

The README's original configuration references these model assets:

- InceptionResNetV1 VGGFace2 ONNX checkpoint.
- DeepPixBiS ONNX checkpoint.
- MiniFASNetV2 checkpoint.

Place the files in the configured checkpoint directory (the default described by the example is `data/checkpoints/`) and ensure the configured filenames match the files that are actually available. Do not assume every checkpoint can be redistributed with the source code or downloaded automatically in every environment.

Consult the model publishers' terms and citations before using or redistributing pretrained weights. See the [Models and Credits](#models-and-credits) section.

## Build a labelled facebank

A facebank stores reference embeddings and labels for identity lookup. It is not a government identity database.

For a single identity:

```bash
python create_facebank.py \
  --images_dir data/images \
  --name sample_person \
  --output data/facebank.csv
```

For multiple identities, use one folder per person:

```bash
python create_facebank.py \
  --images_dir data/identities \
  --subdirs \
  --output data/facebank.csv
```

Append a new identity to an existing facebank:

```bash
python create_facebank.py \
  --images_dir data/images/new_person \
  --name new_person \
  --output data/facebank.csv \
  --append
```

Use only images for which you have an appropriate legal basis and consent. Protect facebank files as sensitive biometric data.

The repository currently tracks three sample face images under `data/images/` for local tests. Verify their provenance, permitted use, and consent before redistributing this fork. Do not add real-person images or face embeddings to public commits without documented authorization.

## Run the webcam demo

```bash
python webcam_test.py
```

A working camera and compatible OpenCV/video dependencies are required.

## Run the Flask API

Create `app/.env` using this template and replace all example values:

```dotenv
DATA_FOLDER=data
RESNET=InceptionResnetV1_vggface2.onnx
DEEPPIX=OULU_Protocol_2_model_0_0.onnx
MINIFAS=MiniFASNetV2.onnx
FACEBANK=facebank.csv

# Generate a random value; never use the example string as a real key.
API_KEYS=replace_with_a_long_random_secret

LIVENESS_THRESHOLD=0.80
FACE_MATCH_THRESHOLD=0.85
IDENTITY_THRESHOLD=0.90

MAX_CONTENT_MB=10
MAX_IMAGE_PIXELS=25000000
RATE_LIMIT=30 per minute
PORT=5000
FLASK_DEBUG=false
```

Generate a key with:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

Start the application:

```bash
python app/app.py
```

The application uses Waitress when configured for its non-debug server mode. Keep debug mode disabled outside local development. Do not expose the service publicly without TLS termination, secret management, request validation, logging controls, monitoring, and an abuse-response plan.

## API endpoints

Protected endpoints require the `X-API-Key` header.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Basic service health check |
| `POST` | `/liveness` | Run liveness analysis on an image |
| `POST` | `/face-match` | Compare a reference image with a selfie |
| `POST` | `/identity` | Search the configured facebank |
| `POST` | `/main` | Run the combined identity/liveness workflow |
| `POST` | `/compare` | Compare two supplied face images |

### Liveness example

Raw image body:

```bash
curl -X POST http://localhost:5000/liveness \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: image/jpeg" \
  --data-binary @selfie.jpg
```

JSON/base64 form:

```bash
curl -X POST http://localhost:5000/liveness \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"image":"<base64-encoded-jpeg>"}'
```

The exact accepted request fields and response schema are defined by the route handlers. Review those handlers before integrating the API into another application.

## E-passport DG2 integration

The repository includes `app/dg2_decoder.py`, which is intended to extract a facial image from the DG2 data group of an e-passport. The face-match API documents support for raw DG2 bytes supplied as hexadecimal text or a previously extracted reference image supplied as base64.

This is a software integration point only. It does not establish the authenticity of the passport, validate the SOD certificate chain, or prove that the portrait belongs to the person presenting the document.

## Test client

The command-line client can exercise the API:

```bash
python app/client.py --service health
python app/client.py --service liveness \
  --image data/images/sample.jpg \
  --api_key "$API_KEY"
```

Other service modes are `face-match`, `identity`, and the JSON/base64 mode documented by the client help:

```bash
python app/client.py --help
```

## Tests

Install pytest if it is not already included:

```bash
python -m pip install pytest
pytest
```

The main test module contains 37 test functions covering face detection, identity verification, liveness, and API routes. A separate DG2 parser module adds 10 malformed-input and TLV-structure tests. Run both with `python -m pytest tests/ -v`; passing software tests do not measure real-world biometric performance.

## Docker

Build and run the container:

```bash
docker build -t face-recognition-liveness .
docker run --rm -p 5000:5000 --env-file app/.env -v "$(pwd)/data:/app/data" face-recognition-liveness
```

Configure the API key, checkpoints, facebank, port, and other runtime settings using the deployment's secret/environment configuration. Do not bake secrets or personal biometric records into the image.

## Security, privacy, and evaluation

Face images, embeddings, and facebank entries are sensitive biometric data. Before any real-world pilot, define a lawful purpose, informed consent, retention/deletion policy, access controls, encryption, audit logging, breach procedures, and independent review.

Thresholds such as `LIVENESS_THRESHOLD` and `FACE_MATCH_THRESHOLD` are configuration values, not validated universal decision boundaries. Evaluation should use representative, consented data and report false-accept and false-reject rates, attack-type coverage, demographic/subgroup performance, calibration, and failure-to-acquire rates. Test across camera types, lighting, compression, pose, masks, and presentation-attack materials.

A liveness model can fail on unseen attack instruments or capture environments. A face match can be wrong due to image quality, age, pose, lighting, or domain shift. Keep human review and fallback procedures for consequential use cases.

## Models and credits

| Component | Upstream source |
|---|---|
| MTCNN / InceptionResNetV1 | [facenet-pytorch](https://github.com/timesler/facenet-pytorch) |
| DeepPixBiS | [Deep Pixel-wise Binary Supervision paper](https://arxiv.org/abs/1907.04047) and [model documentation](https://www.idiap.ch/software/bob/docs/bob/bob.paper.deep_pix_bis_pad.icb2019/master/pix_bis.html) |
| MiniFASNetV2 | [Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing) |

Review each upstream project's license and model-use conditions. This repository's application license, if any, does not automatically relicense third-party model weights or dependencies.

## License

There is currently no root `LICENSE` file. Treat reuse rights as ungranted until the repository owner adds a license. Third-party model weights, dependencies, and the tracked sample face images require separate rights and provenance checks.
