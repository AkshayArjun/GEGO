# SENSORS — what you perceive

Every planning turn you receive:
- **Camera image** (front-facing RGB): use it for semantics — recognise objects, read
  the scene ("a wall", "a red box", "a doorway"). It has NO depth by itself.
- **Robot pose** `[x, y, theta]` in the odom frame (metres, radians). theta=0 faces +x.
  This is where you are. It drifts slowly over long runs but is reliable short-term.
- **Obstacle distance per direction** (from lidar): nearest obstacle in metres in each of
  8 named directions — front, front-left, front-right, left, right, back-left,
  back-right, back. "clear" means nothing within sensor range. This is your DEPTH.
  Combine it with the camera: camera says *what*, lidar says *how far*.

You do NOT get an external map. Everything is from the robot's own point of view, so you
have blind spots (mainly behind you) — that is why you sometimes look around.
