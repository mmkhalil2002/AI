# Robot Arm Pickup Game

## Play a round

1. Enter your name and choose one to five objects in the welcome dialog, then click **Start Gaming**. The app saves your name locally and places that many objects in reachable positions on a **400 × 400 mm** terrain. Click the yellow game-controller icon beside **Exit** to open the same dialog for another round, or **End Gaming** to return to the regular simulator. The gaming button is dimmed in **Real Robot** mode.
2. Select an object on the terrain, then click **Grab**. After a successful pickup, the object disappears and the app shows the number of objects remaining.
3. Keep picking up objects until the terrain is clear. Each game pickup shows flying balloons and reads a personalized congratulations message aloud. After the final pickup, the app celebrates the completed round and returns to regular simulation.

The circular-arrow buttons labeled **Z**, **Y**, and **X** below **Orbit** toggle continuous camera rotation around the corresponding axis. Press a highlighted button again to stop rotation around that axis. **Top** returns to an overhead view.

## Edit the messages

- [Pickup messages](../python/celebration-messages.json) are chosen at random after each successful pickup.
- [Round completion messages](../python/game-completion-messages.json) are chosen at random when the last object is picked up.

Use `{name}` in each message where the player's name should appear. Celebrations play when the player picks up objects in a game round.
