# WarpX CUDA RunPod Container

This container builds CUDA-enabled WarpX binaries for all geometries and keeps
the runtime image focused on running simulations from mounted input and output
directories.

## Build

Build on the owner's `donnager` Debian WSL2 host with the local RTX 5090.
Use cloud GPU nodes only for simulation runs after the owner explicitly
authorizes them. From the WarpX repository root, build a Linux amd64 image:

```bash
docker buildx build --platform linux/amd64 \
    -f Tools/containers/runpod-cuda/Dockerfile \
    -t warpx-cuda-runpod:local --load .
```

Useful build arguments:

```bash
docker buildx build --platform linux/amd64 \
    -f Tools/containers/runpod-cuda/Dockerfile \
    --build-arg NJOBS=8 \
    --build-arg AMREX_CUDA_ARCH="7.5;8.0;8.6;8.9;9.0" \
    --build-arg CMAKE_CUDA_ARCHITECTURES="75-real;80-real;86-real;89-real;90-real;90-virtual" \
    -t warpx-cuda-runpod:local --load .
```

The configured native targets cover GPUs through SM 90. The pinned AMReX CMake
architecture selector does not currently emit native SM 120 code; its SM 90
virtual target includes PTX, which the CUDA 12.8 driver can JIT for an RTX 5090
(compute capability 12.0). This provides a Blackwell execution path, though it
is not native SM 120 code. Narrowing the list makes binaries smaller and the
build faster.

## Run

Mount input files at `/work/inputs` and collect outputs from `/work/outputs`:

```bash
docker run --rm --gpus all \
    -v "$PWD/inputs:/work/inputs:ro" \
    -v "$PWD/results:/work/outputs" \
    warpx-cuda-runpod \
    run 3d inputs
```

All geometry executables are installed:

```bash
warpx.1d
warpx.2d
warpx.3d
warpx.rz
warpx.rcylinder
warpx.rsphere
```

For multi-rank runs inside one container, use `mpirun` directly:

```bash
docker run --rm --gpus all \
    -v "$PWD/inputs:/work/inputs:ro" \
    -v "$PWD/results:/work/outputs" \
    warpx-cuda-runpod \
    mpirun -np 2 warpx.3d /work/inputs/inputs
```

RunPod caveats:

- Select a CUDA-capable pod image/runtime and expose GPUs to Docker.
- Most RunPod templates run as root; Open MPI root execution is enabled in the
  image for that reason.
- Use persistent volumes or network storage for `/work/outputs`; ephemeral pod
  disks can disappear when the pod is stopped.
- The MPI in this image is intended for single-container runs. Multi-node cloud
  MPI needs provider-specific networking and launch configuration.

## Optional S3/R2 Uploads

The runtime includes `uv`, so the AWS CLI can be run on demand with `uvx` instead
of being permanently installed in the image.

To sync results manually:

```bash
docker run --rm --gpus all \
    -e AWS_ACCESS_KEY_ID \
    -e AWS_SECRET_ACCESS_KEY \
    -e AWS_DEFAULT_REGION=auto \
    -e AWS_ENDPOINT_URL=https://<account-id>.r2.cloudflarestorage.com \
    -e WARPX_S3_URI=s3://<bucket>/<prefix> \
    -v "$PWD/results:/work/outputs" \
    warpx-cuda-runpod \
    sync-results
```

To sync automatically after a successful `run` command, add
`-e WARPX_SYNC_RESULTS=1` and the same S3/R2 environment variables.
