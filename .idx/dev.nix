{ pkgs, ... }: {
  # Add python and pytorch to the environment
  packages = [ pkgs.python3 pkgs.python3Packages.pytorch ];
}
