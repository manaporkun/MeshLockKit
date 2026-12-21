# MeshLockKit Agent & Developer Guidelines

This repository contains the standalone **MeshLockKit** Swift package (`Sources/MeshLockKit`), the optional iOS ARKit bridge (`Sources/MeshLockARKit`), the zero-dependency C99 math and geometry core (`core/`), and standalone CoreML export tooling (`scripts/`).

## Local Verification Commands

Keep local verification aligned with `.github/workflows/ci.yml` and `README.md`.

### C99 Core Library (Linux or macOS)

```bash
# Configure & build (CMake Release)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel

# Run CTest
ctest --test-dir build --output-on-failure --no-tests=error

# Build & run with ASan + UBSan (strict C99 -Werror)
clang -std=c99 -O1 -g -Wall -Wextra -Werror \
  -fsanitize=address,undefined -fno-omit-frame-pointer \
  -Icore/include core/src/*.c core/tests/test_core.c -lm -o build/test_core_san
./build/test_core_san

# Verify C++17 header compatibility
printf '#include "meshlock.h"\nint main() { return (MLK_ABI_VERSION > 0) ? 0 : 1; }\n' > build/check_cpp.cpp
clang++ -std=c++17 -Wall -Wextra -Werror -Icore/include -fsyntax-only build/check_cpp.cpp
```

### SwiftPM & iOS Build (macOS 14+ / Xcode)

```bash
# Run MeshLockKit & MeshLockARKit tests (release)
swift test -c release

# Verify iOS build of MeshLockARKit
xcodebuild -scheme MeshLockARKit -destination 'generic/platform=iOS' CODE_SIGNING_ALLOWED=NO build
```

### Export Scripts (Offline Python)

```bash
# Verify standalone export scripts (offline)
python3 -m unittest scripts/test_export_scripts.py -v
```

## Guardrails

- **Core package isolation**: Keep `Sources/MeshLockKit` free of `ARKit`, `RealityKit`, `SwiftUI`, and `UIKit` imports; keep ARKit/UIKit helpers inside `Sources/MeshLockARKit`.
- **No model weights in git**: Do not commit `.mlpackage` or neural network weight files; users export them locally via `scripts/export_models.py`.
- **CI parity**: Keep the verification commands in this file synchronized with `.github/workflows/ci.yml`.
