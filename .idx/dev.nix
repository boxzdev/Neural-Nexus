{ pkgs, ... }: {
  channel = "unstable";
  packages = [
    (pkgs.python3.withPackages (ps: [
      ps.pip
      ps.pytorch
    ]))
  ];
}
