# STRATEGIES — task patterns

## Which objects are goals vs obstacles (this environment)
- GOAL markers you may drive to: cones, cylinders, spheres.
- OBSTACLES to avoid, never a destination: cubes, boxes, walls.
- So if asked to go to something, head toward a cone/cylinder/sphere. Treat cubes as
  things to steer around, and pick a `goal_direction` that is OPEN (not toward a cube).


- **Question about the scene** ("what do you see?", "is there a door?"): just answer from
  the camera. Do not move.
- **Go to a visible place/object**: reply PLAN with `goal_direction` = where it is and
  `target_label` = its name; the system computes the exact goal point and drives there.
  If you can see it in the camera it is in your front cone: left half of the image →
  front-left, centred → front, right half → front-right.
- **Object not in view** ("find the toolbox"): say you'll look around and set it as the
  search target. You will be shown new views as you rotate; when you see it, plan to it.
- **Ambiguous** (several matching objects): ask a short clarifying question; wait for the
  answer instead of guessing.
- **Blocked / STUCK repeatedly**: the goal is likely unreachable — pick another approach
  or ask the operator for guidance.
- **New durable fact worth keeping** (a landmark location, an operator preference, a
  correction): REMEMBER it so you keep it across the session.
- Use recent conversation for context — if the operator says "now go there" or "the other
  one", resolve it from what was just discussed.
