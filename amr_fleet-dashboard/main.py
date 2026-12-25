from __future__ import annotations

import asyncio
import heapq
from collections import deque
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

Cell = tuple[int, int]
Station = Literal["CNC-1", "CNC-2", "Storage", "Charging"]

WIDTH, HEIGHT = 12, 8

STATIONS: dict[str, Cell] = {
    "CNC-1": (1, 1),
    "CNC-2": (1, 6),
    "Storage": (10, 1),
    "Charging": (10, 6),
}

INITIAL_OBSTACLES = {
    (4, 1), (4, 2), (4, 3),
    (7, 4), (7, 5), (7, 6)
}

TICK, DRAIN, CHARGE_RATE, LOW_BATTERY = 0.5, 0.25, 5.0, 20.0

STATIC = Path(__file__).resolve().parent / "static"


# A* pathfinding

def astar(
    start: Cell,
    goal: Cell,
    obstacles: set[Cell]
) -> list[Cell] | None:
    """Shortest four-direction route, excluding start and including goal."""

    if goal in obstacles and goal != start:
        return None

    heuristic = lambda p: (
        abs(p[0] - goal[0]) + abs(p[1] - goal[1])
    )

    frontier = [(heuristic(start), 0, start)]
    cost = {start: 0}
    parent: dict[Cell, Cell] = {}

    while frontier:
        _, g, cell = heapq.heappop(frontier)

        if g != cost[cell]:
            continue

        if cell == goal:
            path = []

            while cell != start:
                path.append(cell)
                cell = parent[cell]

            return path[::-1]

        x, y = cell

        for nxt in (
            (x + 1, y),
            (x - 1, y),
            (x, y + 1),
            (x, y - 1)
        ):
            if not (
                0 <= nxt[0] < WIDTH
                and 0 <= nxt[1] < HEIGHT
            ):
                continue

            if (
                nxt in obstacles
                or g + 1 >= cost.get(nxt, float("inf"))
            ):
                continue

            cost[nxt], parent[nxt] = g + 1, cell

            heapq.heappush(
                frontier,
                (g + 1 + heuristic(nxt), g + 1, nxt)
            )

    return None


# Request models

class TaskRequest(BaseModel):
    pickup: Station
    dropoff: Station


class ObstacleRequest(BaseModel):
    x: int = Field(ge=0, lt=WIDTH, strict=True)
    y: int = Field(ge=0, lt=HEIGHT, strict=True)


# Robot model

@dataclass
class Robot:
    id: str
    pos: Cell
    home: Cell
    battery: float
    status: str = "IDLE"
    path: list[Cell] = field(default_factory=list)
    task: dict | None = None
    target: Cell | None = None
    mode: str | None = None


# Fleet simulation

class Fleet:
    def __init__(self):
        self.robots = [
            Robot("AMR-01", (2, 3), (2, 3), 100),
            Robot("AMR-02", (6, 6), (6, 6), 85),
            Robot("AMR-03", (9, 3), (9, 3), 18),
        ]

        self.obstacles = set(INITIAL_OBSTACLES)
        self.queue = deque()
        self.events = deque(maxlen=15)
        self.completed = 0
        self.next_id = 1
        self.estopped = False
        self.lock = asyncio.Lock()
        self.clients: set[asyncio.Queue] = set()

        self.log("Fleet initialized · 3 AMRs online")

    def log(self, message: str):
        self.events.append({
            "time": datetime.now(timezone.utc).isoformat(),
            "message": message,
        })

    def status(self, robot: Robot, value: str):
        if robot.status != value and value == "BLOCKED":
            self.log(
                f"{robot.id} blocked · waiting for a clear route"
            )

        elif robot.status == "BLOCKED" and value == "MOVING":
            self.log(f"{robot.id} route restored")

        robot.status = value

    def route(
        self, robot: Robot, goal: Cell
    ) -> list[Cell] | None:

        occupied = {
            r.pos for r in self.robots if r is not robot
        }

        # Allow planning toward a temporarily occupied destination.
        # Actual movement into an occupied cell remains prohibited.
        return astar(
            robot.pos,
            goal,
            self.obstacles | (occupied - {goal})
        )

    def plan(self, robot: Robot):
        if robot.target is None:
            robot.path = []
            self.status(robot, "IDLE")
            return

        path = self.route(robot, robot.target)
        robot.path = path if path is not None else []

        occupied = {
            r.pos for r in self.robots if r is not robot
        }

        blocked = (
            path is None
            or (bool(path) and path[0] in occupied)
        )

        self.status(
            robot,
            "BLOCKED" if blocked else
            "MOVING" if path else "IDLE"
        )

    def aim(self, robot: Robot, mode: str, target: Cell):
        robot.mode, robot.target = mode, target
        self.plan(robot)

    def park(self, robot: Robot):
        # Clear shared stations after delivery or charging.

        reserved = set(STATIONS.values()) | self.obstacles

        reserved |= {
            r.pos for r in self.robots if r is not robot
        }

        reserved |= {
            r.home for r in self.robots if r is not robot
        }

        candidates = [
            (x, y)
            for x in range(WIDTH)
            for y in range(HEIGHT)
            if (x, y) not in reserved
        ]

        candidates.sort(key=lambda p: (
            p != robot.home,
            abs(p[0] - robot.pos[0])
            + abs(p[1] - robot.pos[1])
        ))

        for cell in candidates:
            if self.route(robot, cell) is not None:
                self.aim(robot, "park", cell)
                return

        robot.mode, robot.target, robot.path = "park", None, []
        self.status(robot, "BLOCKED")

    def charge(self, robot: Robot):
        self.log(
            f"{robot.id} low battery · routing to Charging"
        )
        self.aim(robot, "charge", STATIONS["Charging"])

    def task_target(self, robot: Robot):
        assert robot.task is not None

        key = (
            "pickup"
            if robot.task["phase"] == "PICKUP"
            else "dropoff"
        )

        self.aim(
            robot, "task", STATIONS[robot.task[key]]
        )

    def arrived(self, robot: Robot):
        if robot.mode == "charge":
            if robot.battery < 100:
                self.status(robot, "IDLE")
            return

        if robot.mode == "park":
            robot.mode, robot.target, robot.path = None, None, []
            self.status(robot, "IDLE")
            return

        if robot.mode == "task" and robot.task:
            task = robot.task

            if task["phase"] == "PICKUP":
                self.log(
                    f'{robot.id} picked up {task["id"]}'
                    f' at {task["pickup"]}'
                )

                task["phase"] = "DROPOFF"
                self.task_target(robot)

            else:
                self.completed += 1

                self.log(
                    f'{robot.id} completed {task["id"]}'
                    f' at {task["dropoff"]}'
                )

                robot.task = None

                if robot.battery < LOW_BATTERY:
                    self.charge(robot)
                else:
                    self.park(robot)

    def reroute(self):
        for robot in self.robots:
            if robot.mode == "park" and (
                robot.target is None
                or robot.target in self.obstacles
            ):
                self.park(robot)
            else:
                self.plan(robot)

            if self.estopped:
                robot.status = "ESTOPPED"

    def tick(self):
        if self.estopped:
            return

        # Each robot may move at most one cell per tick.
        # Current occupancy is checked immediately before movement.

        for robot in self.robots:
            if (
                robot.mode == "charge"
                and robot.pos == STATIONS["Charging"]
            ):
                robot.battery = min(
                    100.0, robot.battery + CHARGE_RATE
                )

                self.status(robot, "IDLE")

                if robot.battery == 100:
                    self.log(f"{robot.id} fully charged")

                    if robot.task:
                        self.task_target(robot)
                    else:
                        self.park(robot)

                continue

            # Preserve active jobs when a battery break is required.

            if (
                robot.mode != "charge"
                and robot.battery < LOW_BATTERY
            ):
                self.charge(robot)

            if robot.mode == "park" and (
                robot.target is None
                or robot.target in self.obstacles
            ):
                self.park(robot)

            # FIFO task assignment.

            if robot.mode is None and self.queue:
                robot.task = self.queue.popleft()
                robot.task["phase"] = "PICKUP"

                self.log(
                    f'{robot.id} assigned {robot.task["id"]}'
                )

                self.task_target(robot)

            if robot.target is None:
                continue

            if robot.pos == robot.target:
                self.arrived(robot)
                continue

            occupied = {
                r.pos for r in self.robots if r is not robot
            }

            if (
                not robot.path
                or robot.path[0] in self.obstacles | occupied
            ):
                self.plan(robot)

            if (
                not robot.path
                or robot.path[0] in self.obstacles | occupied
            ):
                continue

            if robot.battery < DRAIN:
                robot.path = []
                self.status(robot, "BLOCKED")
                continue

            robot.pos = robot.path.pop(0)

            robot.battery = max(
                0, round(robot.battery - DRAIN, 2)
            )

            self.status(robot, "MOVING")

            if robot.pos == robot.target:
                self.arrived(robot)

    def snapshot(self):
        return {
            "width": WIDTH,
            "height": HEIGHT,

            "stations": {
                name: list(cell)
                for name, cell in STATIONS.items()
            },

            "obstacles": [
                list(cell)
                for cell in sorted(self.obstacles)
            ],

            "fleet_status": (
                "ESTOPPED" if self.estopped else "ACTIVE"
            ),

            "queued_jobs": len(self.queue),
            "completed_jobs": self.completed,

            "robots": [
                {
                    "id": r.id,
                    "x": r.pos[0],
                    "y": r.pos[1],
                    "battery": r.battery,
                    "status": r.status,

                    "path": [
                        list(cell) for cell in r.path
                    ],

                    "current_task": (
                        dict(r.task) if r.task else None
                    ),

                    "activity": (
                        "Charging"
                        if r.mode == "charge"
                        and r.pos == STATIONS["Charging"]
                        else "To charging"
                        if r.mode == "charge"
                        else "Parking"
                        if r.mode == "park"
                        else "On task"
                        if r.mode == "task"
                        else "Standby"
                    ),
                }
                for r in self.robots
            ],

            "events": list(self.events),

            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
        }

    def publish(self):
        # Latest-state queues prevent slow WebSocket clients
        # from blocking the simulation.

        state = self.snapshot()

        for q in self.clients:
            if q.full():
                q.get_nowait()

            q.put_nowait(state)


fleet = Fleet()


# Background simulation loop

async def simulation():
    while True:
        await asyncio.sleep(TICK)

        async with fleet.lock:
            fleet.tick()
            fleet.publish()


# FastAPI lifespan management

@asynccontextmanager
async def lifespan(app: FastAPI):
    worker = asyncio.create_task(simulation())

    try:
        yield

    finally:
        worker.cancel()

        with suppress(asyncio.CancelledError):
            await worker


app = FastAPI(
    title="AMR Fleet & Task Dashboard",
    lifespan=lifespan
)

app.mount(
    "/static",
    StaticFiles(directory=STATIC),
    name="static"
)


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
async def health():
    return {"status": "ok"}


# Task dispatch endpoint

@app.post("/api/tasks", status_code=201)
async def add_task(body: TaskRequest):
    if body.pickup == body.dropoff:
        raise HTTPException(
            400, "Pickup and dropoff must differ"
        )

    async with fleet.lock:
        if len(fleet.queue) >= 100:
            raise HTTPException(409, "Task queue is full")

        task = {
            "id": f"JOB-{fleet.next_id:04d}",
            "pickup": body.pickup,
            "dropoff": body.dropoff,
        }

        fleet.next_id += 1
        fleet.queue.append(task)

        fleet.log(
            f'{task["id"]} queued · '
            f'{body.pickup} → {body.dropoff}'
        )

        fleet.publish()

        return {"task": dict(task)}


# Dynamic obstacle endpoint

@app.post("/api/obstacles/toggle")
async def toggle_obstacle(body: ObstacleRequest):
    cell = (body.x, body.y)

    async with fleet.lock:
        if (
            cell in STATIONS.values()
            or any(r.pos == cell for r in fleet.robots)
        ):
            raise HTTPException(
                409, "Cannot block a station or robot"
            )

        added = cell not in fleet.obstacles

        if added:
            fleet.obstacles.add(cell)
        else:
            fleet.obstacles.remove(cell)

        fleet.log(
            f"Obstacle {'added' if added else 'removed'}"
            f" at {cell}"
        )

        fleet.reroute()
        fleet.publish()

        return {
            "x": body.x,
            "y": body.y,
            "blocked": added
        }


# Global emergency stop

@app.post("/api/estop")
async def estop():
    async with fleet.lock:
        if not fleet.estopped:
            fleet.estopped = True

            for r in fleet.robots:
                r.status = "ESTOPPED"

            fleet.log("EMERGENCY STOP · fleet frozen")
            fleet.publish()

        return {"fleet_status": "ESTOPPED"}


# Resume operation

@app.post("/api/resume")
async def resume():
    async with fleet.lock:
        if fleet.estopped:
            fleet.estopped = False
            fleet.reroute()

            fleet.log("Fleet resumed")
            fleet.publish()

        return {"fleet_status": "ACTIVE"}


# Real-time WebSocket telemetry

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()

    q: asyncio.Queue = asyncio.Queue(maxsize=1)

    async with fleet.lock:
        fleet.clients.add(q)
        q.put_nowait(fleet.snapshot())

    async def send_states():
        while True:
            await asyncio.wait_for(
                ws.send_json(await q.get()),
                timeout=5
            )

    async def watch_disconnect():
        while True:
            if (
                await ws.receive()
            )["type"] == "websocket.disconnect":
                return

    producers = [
        asyncio.create_task(send_states()),
        asyncio.create_task(watch_disconnect()),
    ]

    try:
        done, _ = await asyncio.wait(
            producers,
            return_when=asyncio.FIRST_COMPLETED
        )

        for task in done:
            task.result()

    except (
        WebSocketDisconnect,
        RuntimeError,
        OSError,
        asyncio.TimeoutError
    ):
        pass

    finally:
        for task in producers:
            task.cancel()

        await asyncio.gather(
            *producers,
            return_exceptions=True
        )

        async with fleet.lock:
            fleet.clients.discard(q)

        with suppress(
            WebSocketDisconnect, RuntimeError, OSError
        ):
            await ws.close()