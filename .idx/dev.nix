{ pkgs, ... }: {
  channel = "unstable";
  packages = [ pkgs.python3 pkgs.python3Packages.pip pkgs.pytorch ];
}
