{
  description = "ouroboros: pinned hardware toolchain";

  # nixpkgs-unstable at revision 5845f98838c9, fetched as a release tarball. flake.lock pins its hash.
  inputs.nixpkgs.url = "https://releases.nixos.org/nixpkgs/nixpkgs-27.05pre1140914.5845f98838c9/nixexprs.tar.zst";

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "aarch64-darwin" ];
      forAll = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in {
      # Hardware tools only. Python dependencies come from pyproject.toml.
      devShells = forAll (pkgs: {
        default = pkgs.mkShell {
          packages = [ pkgs.circt pkgs.iverilog pkgs.yosys ];
        };
        # Adds place and route, for experiments/wide-layer-layout.
        layout = pkgs.mkShell {
          packages = [ pkgs.circt pkgs.iverilog pkgs.yosys pkgs.openroad ];
        };
        # Adds circuit simulation, for experiments/rom-block.
        rom = pkgs.mkShell {
          packages = [ pkgs.circt pkgs.iverilog pkgs.yosys pkgs.openroad pkgs.xyce ];
        };
      });
    };
}
