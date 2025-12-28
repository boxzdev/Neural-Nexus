{ pkgs, ... }: {
  channel = "stable-24.05";
  packages = [
    (pkgs.python3.withPackages (ps: [
      ps.pip
      ps.pytorch
      ps.flask
    ]))
  ];
  idx = {
    previews = {
      enable = true;
      previews = {
        web = {
          command = ["python" "app.py"];
          manager = "web";
        };
      };
    };
  };
}
