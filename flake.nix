{
  description = "Development environment for MARL-E: CLV-aware Pricing in MARL";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs =
    {
      self,
      nixpkgs,
      flake-utils,
    }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = import nixpkgs {
          inherit system;
          config.allowUnfree = true;
        };

        pythonEnv = pkgs.python311.withPackages (
          ps: with ps; [
            pandas
            numpy
            scikit-learn
            lightgbm
            joblib
            torch
            gymnasium
            matplotlib
            seaborn
            ipython
            jupyter
            tqdm
          ]
        );
      in
      {
        devShells.default = pkgs.mkShell {
          buildInputs = [
            pythonEnv
            pkgs.stdenv.cc.cc.lib
          ];

          shellHook = ''
            export LD_LIBRARY_PATH="${pkgs.stdenv.cc.cc.lib}/lib:$LD_LIBRARY_PATH"
            echo "--- MARL-E Development Environment ---"
            echo "Python version: $(python --version)"
            echo "Available commands: python, jupyter, train_model.py"
          '';
        };
      }
    );
}
