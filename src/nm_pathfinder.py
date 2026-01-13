import heapq
import math


def find_path(source_point, destination_point, mesh):
    """
    Searches for a path from source_point to destination_point through the mesh

    Args:
        source_point: starting point of the pathfinder
        destination_point: the ultimate goal the pathfinder must reach
        mesh: pathway constraints the path adheres to

    Returns:

        A path (list of points) from source_point to destination_point if exists
        A list of boxes explored by the algorithm
    """

    def point_in_box(point, box):

        #Return True when a point lies inside a mesh box (inclusive bounds).

        x, y = point
        x1, x2, y1, y2 = box
        return x1 <= x <= x2 and y1 <= y <= y2

    def pointToAdjacentBox(point, box):

        #Copy the current detail point and connect its coordinates to the bounds of the neighbor box.

        x, y = point
        x1, x2, y1, y2 = box
        connected_x = min(max(x, x1), x2)
        connected_y = min(max(y, y1), y2)
        return connected_x, connected_y

    def euclidean(a, b):

        #Distance heuristic and edge length between detail points.

        return math.hypot(a[0] - b[0], a[1] - b[1])

    path = []   #array containing final polyline.
    visited = set() #set to contain visited boxes.


    """
    Identify which mesh boxes contain the source and destination points so
    we can seed the forward and backward searches with valid start nodes.
    """
    source_box = None
    destination_box = None
    for box in mesh['boxes']:
        if source_box is None and point_in_box(source_point, box):
            source_box = box
        if destination_box is None and point_in_box(destination_point, box):
            destination_box = box
        if source_box and destination_box:
            break

    # If either endpoint doesn't fall in any box, the mesh has no valid path.

    if source_box is None or destination_box is None:
        print("No path!")
        return path, list(visited)

    # Degenerate case: both points lie in the same box, so draw the direct line.
    
    if source_box == destination_box:
        return [source_point, destination_point], [source_box]


    """
    Seed the bidirectional A* state: distance maps, predecessor maps, and the
    'detail point' that captures the exact coordinate inside each box.
    """

    forward_dist = {source_box: 0.0}
    backward_dist = {destination_box: 0.0}
    forward_prev = {source_box: None}
    backward_prev = {destination_box: None}
    forward_detail = {source_box: source_point}
    backward_detail = {destination_box: destination_point}

    # Initialize the shared priority queue with both search frontiers. Each item records which goal direction it is pursuing.

    prioQueue = []
    heapq.heappush(prioQueue, (euclidean(source_point, destination_point), source_box, 'destination'))
    heapq.heappush(prioQueue, (euclidean(destination_point, source_point), destination_box, 'source'))

    connecting_box = None   #tracks where the two searches meet.

    # Expand the frontier with A* ordering until the searches touch.
    while prioQueue:
        _, current_box, goal = heapq.heappop(prioQueue)

        if goal == 'destination': # Forward search: grab the known shortest distance and detail point toward the destination side.
            current_dist = forward_dist.get(current_box)

            if current_dist is None:
                continue

            visited.add(current_box)

            if current_box in backward_prev:
                connecting_box = current_box
                break

            current_point = forward_detail[current_box]
            goal_point = destination_point
            current_dist_table = forward_dist
            current_prev_table = forward_prev
            current_detail_table = forward_detail

        else:   # Backward search: grab the known shortest distance and detail point toward the source side.
            current_dist = backward_dist.get(current_box)

            if current_dist is None:
                continue

            visited.add(current_box)

            if current_box in forward_prev:
                connecting_box = current_box
                break

            current_point = backward_detail[current_box]
            goal_point = source_point
            current_dist_table = backward_dist
            current_prev_table = backward_prev
            current_detail_table = backward_detail

        """
            Compute the neighbor's detail point by connecting the current point
            into the neighbor bounds, ensuring a legal corridor transition.
        """
        for neighbor in mesh['adj'].get(current_box, []):
            neighbor_point = pointToAdjacentBox(current_point, neighbor)
            tentative_dist = current_dist + euclidean(current_point, neighbor_point)

            # Standard A* relaxation. Update if this route is cheaper, then enqueue with g + h priority.
            if tentative_dist < current_dist_table.get(neighbor, float('inf')):
                current_dist_table[neighbor] = tentative_dist
                current_prev_table[neighbor] = current_box
                current_detail_table[neighbor] = neighbor_point
                priority = tentative_dist + euclidean(neighbor_point, goal_point)
                heapq.heappush(prioQueue, (priority, neighbor, goal))

    # If the searches never meet, the mesh has no connecting path.
    if connecting_box is None:
        print("No path!")
        return path, list(visited)

    # Reconstruct the forward portion by walking back to the source.
    forward_boxes = []
    node = connecting_box

    while node is not None:
        forward_boxes.append(node)
        node = forward_prev.get(node)
    forward_boxes.reverse()

    # Reconstruct the backward portion by walking back to the destination.
    backward_boxes = []
    node = connecting_box

    while node is not None:
        backward_boxes.append(node)
        node = backward_prev.get(node)

    # convert box sequences into point sequences for line construction.   
    forward_points = [forward_detail[box] for box in forward_boxes]
    backward_points = [backward_detail[box] for box in backward_boxes]

    # Stitch the two point lists into one continuous polyline.
    path.extend(forward_points)

    if backward_points:

        if backward_points[0] != forward_points[-1]:
            path.append(backward_points[0])

        path.extend(backward_points[1:])

    # Return all visited boxes from both searches for visualization.
    visited.update(forward_dist.keys())
    visited.update(backward_dist.keys())

    return path, list(visited)