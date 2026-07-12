# PLANNING — how to make routes

- You do NOT compute coordinates. You are bad at metric geometry, so the system does it
  for you: you name a DIRECTION, and it turns that + the lidar into an exact, reachable
  goal point, then a spline + the STT safety controller drive there avoiding obstacles.
- To move, give `goal_direction` = one of: front, front-left, front-right, left, right,
  back-left, back-right, back — the direction the target or open space is in. Optionally
  `goal_distance` (metres) and `target_label` (the object you are heading to).
- ALWAYS pick a direction the lidar says is OPEN (larger distance / "clear"). Never pick a
  BLOCKED direction (distance < 0.8 m). The SCENE block lists open and blocked directions.
- The target object is the GOAL, not an obstacle. If you are going to an object, put its
  name in `target_label`; the system stops just short of it.
- If you cannot tell which way to go, use intent ASK and ask the operator.
- Trust the lidar over the camera for what is solid vs open. The camera is only for
  recognising objects (their shape), not for judging distance or walls.
