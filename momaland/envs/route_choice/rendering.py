"""Draw directed traffic flows without changing the road network or driver state."""

import networkx as nx
import numpy as np
import pygame

from momaland.utils.rendering import PygameRenderer


_INK = (31, 55, 69)
_ORIGIN = (0, 139, 111)
_DESTINATION = (203, 62, 73)
_WHITE = (255, 255, 255)


def _flow_color(ratio):
    """Map nonzero flow from green through amber to red, leaving unused roads gray."""
    if not ratio:
        return (180, 196, 207)
    if ratio < 0.5:
        return (int(30 + 410 * ratio), int(154 + 36 * ratio), int(109 - 140 * ratio))
    return (int(235 - 42 * (ratio - 0.5)), int(172 - 234 * (ratio - 0.5)), int(39 + 22 * (ratio - 0.5)))


def _layout(graph, size, radius):
    """Fit the graph between the header and key, reserving a separate site for each junction."""
    width, height = size
    if len(graph) == 4 and graph.number_of_edges() == 5 and nx.is_directed_acyclic_graph(graph):
        # In the classic Braess diamond, traffic travels left to right with one cross-link.
        return dict(
            zip(
                nx.topological_sort(graph),
                [(90, height // 2), (width // 2, 115), (width // 2, height - 115), (width - 90, height // 2)],
            )
        )

    # Use undirected distances for placement. Direction is encoded by the arrowheads.
    layout = nx.spring_layout(graph.to_undirected(), seed=42, iterations=100)
    points = np.array(list(layout.values()))
    points = (points - points.min(axis=0)) / np.maximum(np.ptp(points, axis=0), 1e-6)
    points = points * (width - 120, height - 200) + (60, 100)

    # A spring layout alone can put several junctions within one node diameter.
    # Keep the continuous positions on small graphs and snap crowded networks to free sites.
    if len(graph) > 30:
        pitch = radius * 4
        sites = np.mgrid[45 : width - 44 : pitch, 90 : height - 84 : pitch].reshape(2, -1).T.astype(float)
        for i, point in enumerate(points):
            nearest = np.argmin(np.sum((sites - point) ** 2, axis=1))
            points[i] = sites[nearest]
            sites[nearest] = np.inf
    return dict(zip(layout, np.rint(points).astype(int).tolist()))


class RouteChoiceRenderer(PygameRenderer):
    """Cache junction positions and draw the current link flows on demand."""

    def __init__(self, mode, graph, od):
        """Choose a scale for the network and classify origin and destination nodes independently."""
        if len(graph) <= 8:
            size, self.radius = (840, 560), 24
        elif len(graph) <= 30:
            size, self.radius = (1100, 800), 18
        else:
            size, self.radius = (1280, 960), 6
        super().__init__(mode, size, "MO-RouteChoice")
        self.positions = _layout(graph, size, self.radius)
        self.origins = {pair.split("|")[0] for pair in od}
        self.destinations = {pair.split("|")[1] for pair in od}
        self.edges = [(u, v, graph.has_edge(v, u)) for u, v in graph.edges]

    def _node(self, center, radius, origin, destination):
        """Split the ring when a junction serves both roles."""
        color = _ORIGIN if origin else _DESTINATION if destination else (91, 113, 132)
        pygame.draw.circle(self.surface, color, center, radius)
        if origin and destination:
            pygame.draw.circle(self.surface, _DESTINATION, center, radius, draw_bottom_left=True, draw_bottom_right=True)
        pygame.draw.circle(self.surface, _WHITE, center, radius - (4 if radius > 10 else 2))

    def _road(self, u, v, reciprocal, ratio):
        """Offset opposite directions and stagger their flow labels along the two lanes."""
        start, end = pygame.Vector2(self.positions[u]), pygame.Vector2(self.positions[v])
        direction = (end - start).normalize()
        normal = pygame.Vector2(-direction.y, direction.x)
        radius = self.radius
        offset = normal * (radius * 0.48 if reciprocal else 0)
        inset = radius * (0.88 if reciprocal else 1)
        start += offset + direction * inset
        end += offset - direction * inset
        color = _flow_color(ratio)
        width = max(1, round((2 + 8 * ratio) * radius / 24))
        length = min(radius * 0.78, start.distance_to(end) * 0.4)
        base = end - direction * length
        wing = normal * length * 0.55
        pygame.draw.line(self.surface, color, start, base, width)
        pygame.draw.polygon(self.surface, color, [base - wing, end, base + wing])
        return start.lerp(end, 0.35 if reciprocal else 0.5)

    def draw(self, flows, avg_tt, drivers):
        """Draw a labelled small graph or a compact overview for dense networks."""
        width, height = self.surface.get_size()
        self.surface.fill((244, 248, 251))
        pygame.draw.rect(self.surface, _INK, (0, 0, width, 58))
        self.text("MO-RouteChoice", (124, 30), 32, _WHITE)
        self.text(f"{drivers:,} drivers", (width - 365, 30), 23, _WHITE)
        self.text(f"Mean travel time   {avg_tt:.3f}", (width - 155, 30), 23, _WHITE)

        peak = max(flows.values(), default=0)
        labels = []
        # Draw busier links last so unused roads cannot obscure traffic at crossings.
        for u, v, reciprocal in sorted(self.edges, key=lambda edge: flows[f"{edge[0]}-{edge[1]}"]):
            flow = flows[f"{u}-{v}"]
            center = self._road(u, v, reciprocal, flow / max(1, peak))
            if flow and self.radius > 10:
                labels.append((flow, center))

        occupied = [
            pygame.Rect(x - self.radius, y - self.radius, self.radius * 2, self.radius * 2) for x, y in self.positions.values()
        ]
        for flow, center in reversed(labels):
            box = pygame.Rect(0, 0, 12 + 10 * len(str(flow)), 22)
            box.center = round(center.x), round(center.y)
            if box.collidelist(occupied) == -1:
                pygame.draw.rect(self.surface, _WHITE, box, border_radius=6)
                pygame.draw.rect(self.surface, (185, 202, 212), box, 1, border_radius=6)
                self.text(flow, box.center, 20, _INK)
                occupied.append(box)

        for node, center in self.positions.items():
            self._node(center, self.radius, node in self.origins, node in self.destinations)
            if self.radius > 10:
                self.text(node, center, self.radius + 3, _INK)

        y = height - 30
        pygame.draw.rect(self.surface, _WHITE, (0, height - 60, width, 60))
        for x, label in [(30, "Origin"), (148, "Destination"), (285, "Both")]:
            self._node((x, y), 10, label != "Destination", label != "Origin")
            self.text(label, (x + 60, y), 20, _INK)
        self.text("Link flow", (width - 365, y), 21, _INK)
        for i, (label, ratio) in enumerate([("Low", 0.01), ("Mid", 0.5), ("Peak", 1.0)]):
            x = width - 300 + 102 * i
            pygame.draw.line(self.surface, _flow_color(ratio), (x, y), (x + 25, y), 3 + 3 * i)
            self.text(label, (x + 56, y), 20, _INK)
