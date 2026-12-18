# Local Studio worker image

Build the CPU worker from the same committed revision as the API. Stage only tracked CMake, engine, worker and Dockerfile inputs. Verify the Core and SDK wheels against their trees and pins separately. The C++ worker image contains no Python wheel.

```sh
make test-packages OUT=/tmp/sprezzatura-dist
python tools/build_image.py /tmp/sprezzatura-dist --stage-only /tmp/sprezzatura-context
python tools/build_image.py /tmp/sprezzatura-dist --variant cpu
```

Each output directory must be new. Staging returns `NOT_RUN`. The local build checks the executable digest against the builder output using the inspected image ID, with networking disabled. It does not push an image. Production still needs independent image provenance and qualification of the actual deployment.

For the combined stack, follow [Studio](../../studio/README.md). The API and worker share the same binary digest and a directory owned by UID 10001. Use a private filesystem and retain the compatible worker image with each backup.

For the independent native package, see the [standalone CPU container](../guides/operations/native-package.md#standalone-cpu-container).

## Build an integrated image

Build the native worker and control services together with `docker compose -f studio/docker-compose.yml build worker api preview`. The API image includes the digest of the worker built from the same source tree. The worker compares the executable digest before accepting each job.

## Capture the Studio contract

With the stack running, save the authenticated responses of `GET /v1/capabilities` and `GET /v1/operations` alongside the inspected image IDs and exact Git revision. Compare the binary SHA-256 to `sha256sum /usr/local/bin/sprezzatura` in the worker image. Keep those responses separate from the [historical capture](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/docs/migration/image.md#capture-the-studio-contract).
