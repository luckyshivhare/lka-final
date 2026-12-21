import rclpy
from rclpy.node import Node

from a_msgs.msg import LaneDetection, VehicleStatus


class TestDataPublisher(Node):

    def __init__(self):
        super().__init__('test_data_publisher')

        self.lane_pub = self.create_publisher(
            LaneDetection,
            '/perception/lane_detection',
            10
        )

        self.status_pub = self.create_publisher(
            VehicleStatus,
            '/vehicle/status',
            10
        )

        self.timer = self.create_timer(0.02, self.publish_data)

        self.get_logger().info(
            'Test publisher started: Lane 30 Hz, Vehicle status 50 Hz'
        )

    def publish_data(self):

        lane = LaneDetection()
        lane.header.stamp = self.get_clock().now().to_msg()
        lane.lane_detected = True

        # Simulated lane position and heading error
        lane.lateral_offset_m = 0.30
        lane.heading_error_rad = 0.05
        lane.confidence = 1.0

        self.lane_pub.publish(lane)

        status = VehicleStatus()
        status.header.stamp = self.get_clock().now().to_msg()

        # Simulated vehicle moving at 5 m/s
        status.actual_speed_mps = 5.0
        status.actual_steering_position = 35.0
        status.llc_healthy = True
        status.can_connected = True
        status.fault_code = 0

        self.status_pub.publish(status)


def main(args=None):
    rclpy.init(args=args)
    node = TestDataPublisher()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
