{ pkgs, ... }: {
  channel = "stable-24.05";
  packages = [
    (pkgs.python3.withPackages (ps: [
      ps.pip
      ps.pytorch
      ps.flask
      ps.gunicorn
    ]))
  ];
  idx = {
    previews = {
      enable = true;
      previews = {
        web = {
          command = ["gunicorn" "--bind" "0.0.0.0:$PORT" "app:app"];
          manager = "web";
        };
      };
    };
  };
}
