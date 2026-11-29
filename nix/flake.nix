{
  description = "NInfer-all for one RTX 4090 (sm_89, CUDA 13.5): Ternary Bonsai 2.5 27B PQ2_0 + Tencent DSpine, several agents at once";

  inputs = {
    # The nixpkgs revision this machine's system uses (/etc/nixos/flake.lock): its CUDA 13.5
    # toolkit is already in the store, so the build downloads no second toolkit.
    nixpkgs.url = "github:NixOS/nixpkgs/2786a2a72088ecf32aea5b3ec52099e6a7cff78f";
    # Upstream master at the commit these configs were checked against (2026-11-26). Taken as plain
    # source: its own flake pins CUDA 12.9, which we do not use. Bump this rev deliberately.
    ninfer-src = {
      url = "github:iamwavecut/ninfer-all/3adc6fa68273a3357c88b75c8f9de6fa31553672";
      flake = false;
    };
  };

  outputs =
    { self, nixpkgs, ninfer-src }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config.allowUnfree = true; # CUDA toolkit
      };
      inherit (pkgs) lib;

      cudaPackages = pkgs.cudaPackages_13_5;
      cuda = cudaPackages.cudatoolkit;
      # Host compiler: GCC 16.2.0 (per issue #1), paired with CUDA 13.5.37 and Raptor Lake host
      # optimization flags (-O3 -march=raptorlake -mtune=raptorlake).
      stdenv = pkgs.gcc16Stdenv;

      # Parallel compile jobs. Measured on this box (2026-11-26, -j6 build): the heaviest job peaked at
      # 1.25 GiB (cc1plus) and MemAvailable never fell below 24.2 GiB, so 16 jobs fit even if all
      # peak at once (20 GiB); 28 could OOM the desktop. The value is part of the derivation, so
      # changing it rebuilds.
      buildJobs = 16;

      # The FFmpeg and dav1d archives upstream's cmake/MediaSources.cmake pins (same hashes as its
      # flake.nix). The build compiles them and links them statically.
      mediaSources = pkgs.linkFarm "ninfer-media-sources" [
        {
          name = "ffmpeg-9.0.2.tar.xz";
          path = pkgs.fetchurl {
            urls = [
              "https://ffmpeg.org/releases/ffmpeg-9.0.2.tar.xz"
              "https://distfiles.gentoo.org/distfiles/62/ffmpeg-9.0.2.tar.xz"
            ];
            sha256 = "8c3850283eb25fa026482078a04051e0be17347b09ef81a0849bec15a96e002e";
          };
        }
        {
          name = "dav1d-1.5.4.tar.xz";
          path = pkgs.fetchurl {
            urls = [
              "https://downloads.videolan.org/pub/videolan/dav1d/1.5.4/dav1d-1.5.4.tar.xz"
              "https://distfiles.gentoo.org/distfiles/8b/dav1d-1.5.4.tar.xz"
            ];
            sha256 = "686616b7c69eb88d44459391ab25cac13b6647a3b288835c5784e71c1514a5c5";
          };
        }
        {
          name = "mbedtls-4.3.0.tar.bz2";
          path = pkgs.fetchurl {
            urls = [
              "https://github.com/Mbed-TLS/mbedtls/releases/download/mbedtls-4.3.0/mbedtls-4.3.0.tar.bz2"
            ];
            sha256 = "1c87cba094cb40f097ebe0eba440a74939b71dab4e1d0d566bc90749ff381d18";
          };
        }
      ];

      mkNinfer =
        { enableSfu ? false }:
        assert lib.assertMsg (lib.versions.majorMinor cuda.version == "13.5")
          "expected CUDA 13.5, got ${cuda.version}";
        stdenv.mkDerivation {
          pname = if enableSfu then "ninfer-all-sm89-cuda13.5-sfu" else "ninfer-all-sm89-cuda13.5";
          version = "0-unstable-2026-11-29";
          src = ninfer-src;

          nativeBuildInputs = [
            pkgs.cmake
            pkgs.ninja
            pkgs.meson
            pkgs.nasm
            pkgs.pkg-config
            cuda
            # RUNPATH /run/opengl-driver/lib, so the binaries find NixOS's libcuda.so.1 without
            # LD_LIBRARY_PATH.
            pkgs.autoAddDriverRunpath
          ];
          buildInputs = [
            pkgs.zlib
            pkgs.curl
          ];

          # meson builds dav1d inside the CMake build; it must not take over the configure phase.
          dontUseMesonConfigure = true;

          cmakeFlags = [
            # Native Ada build (RTX 4090 sm_89) + Raptor Lake (i7-14700K) host flags with GCC 16.2.
            "-DCMAKE_CUDA_ARCHITECTURES=89"
            "-DCMAKE_CUDA_COMPILER=${cuda}/bin/nvcc"
            "-DCMAKE_CUDA_HOST_COMPILER=${stdenv.cc}/bin/c++"
            "-DCUDAToolkit_ROOT=${cuda}"
            "-DCMAKE_BUILD_TYPE=Release"
            "-DNINFER_BUILD_APPS=ON"
            "-DBUILD_TESTING=OFF"
            "-DNINFER_BUILD_BENCHMARKS=OFF"
            "-DNINFER_MEDIA_SOURCES_DIR=${mediaSources}"
          ]
          ++ lib.optionals enableSfu [
            "-DNINFER_SFU_SIGMOID_SILU=ON"
            "-DNINFER_SFU_SOFTPLUS=ON"
            "-DNINFER_BF16_RESIDUAL_ADD=ON"
          ];

          preConfigure = ''
            cmakeFlagsArray+=(
              "-DCMAKE_C_FLAGS_RELEASE=-O3 -march=raptorlake -mtune=raptorlake -DNDEBUG"
              "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -march=raptorlake -mtune=raptorlake -DNDEBUG"
              "-DCMAKE_CUDA_FLAGS_RELEASE=-O3 -Xcompiler=-O3,-march=raptorlake,-mtune=raptorlake -DNDEBUG"
            )
          '';

          enableParallelBuilding = true;
          preBuild = ''
            if [ "''${NIX_BUILD_CORES:-0}" -eq 0 ] || [ "$NIX_BUILD_CORES" -gt ${toString buildJobs} ]; then
              export NIX_BUILD_CORES=${toString buildJobs}
            fi
          '';

          # nixpkgs' cmake hook builds in a build/ subdirectory, where the apps land under apps/.
          installPhase = ''
            runHook preInstall
            for app in ninfer ninfer-serve ninfer-calibrate ninfer-perplexity; do
              install -Dm755 "apps/$app" "$out/bin/$app"
            done
            runHook postInstall
          '';

          meta = {
            description = "NInfer-all, sm_89 (RTX 4090), CUDA 13.5" + lib.optionalString enableSfu " (SM89 SFU)";
            homepage = "https://github.com/iamwavecut/ninfer-all";
            license = lib.licenses.asl20;
            platforms = [ "x86_64-linux" ];
          };
        };
      ninfer = mkNinfer { enableSfu = false; };
      ninfer-sfu = mkNinfer { enableSfu = true; };
      # Upstream's GGUF -> .ninfer converter (tools/convert) from the same pinned source, on CPU.
      convertPython = pkgs.python3.withPackages (p: [
        p.torch
        p.numpy
        p.safetensors
        p.gguf
      ]);
      ninfer-convert = pkgs.writeShellApplication {
        name = "ninfer-convert";
        runtimeInputs = [ convertPython ];
        text = ''
          export PYTHONDONTWRITEBYTECODE=1
          cd ${ninfer-src}
          exec python -m tools.convert "$@"
        '';
      };
    in
    {
      packages.${system} = {
        default = ninfer-sfu;
        inherit ninfer ninfer-sfu ninfer-convert;
      };

      apps.${system} = {
        default = {
          type = "app";
          program = "${ninfer}/bin/ninfer-serve";
        };
        serve = {
          type = "app";
          program = "${ninfer}/bin/ninfer-serve";
        };
        cli = {
          type = "app";
          program = "${ninfer}/bin/ninfer";
        };
      };

      devShells.${system} = {
        default = pkgs.mkShell {
          packages = [ ninfer pkgs.jq pkgs.curl ];
        };
        engine-build = (pkgs.mkShell.override { inherit stdenv; }) {
          packages = [
            pkgs.cmake
            pkgs.ninja
            pkgs.meson
            pkgs.nasm
            pkgs.pkg-config
            cuda
            pkgs.zlib
            pkgs.curl
            pkgs.python3
            pkgs.jq
            pkgs.git
          ];
          NINFER_MEDIA_SOURCES_DIR = "${mediaSources}";
          CUDA_ROOT = "${cuda}";
          shellHook = ''
            export NIX_LDFLAGS="-rpath /run/opengl-driver/lib ''${NIX_LDFLAGS:-}"
          '';
        };
      };
    };
}
