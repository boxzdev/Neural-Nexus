{ pkgs, ... }: {
  channel = "unstable";
  packages = [
    pkgs.python3
    pkgs.pip
    pkgs.pytorch
  ];
}
