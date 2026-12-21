import math
import time

import rclpy
from rclpy.node import Node

from a_msgs.msg import LaneDetection, VehicleStatus, VehicleControl


class StanleyController(Node):

    def __init__(self):
        super().__init__('stanley_controller')

        # Controller parameters
        self.declare_parameter('control_rate', 50.0)
        self.declare_parameter('stanley_gain', 1.0)
        self.declare_parameter('softening_constant', 1.0)

        # Steering calibration
        self.declare_parameter('steering_center', 35.0)
        self.declare_parameter('steering_scale', 0.0)
        self.declare_parameter('max_steering_angle_rad', 0.5)

        # Safety parameters
        self.declare_parameter('max_lane_age', 0.2)
        self.declare_parameter('max_status_age', 0.5)
        self.declare_parameter('min_confidence', 0.8)

        # Vehicle control is disabled by default
        self.declare_parameter('enable_control', False)

        # Topic parameters
        self.declare_parameter(
            'lane_topic',
            '/perception/lane_detection'
        )
        self.declare_parameter(
            'status_topic',
            '/vehicle/status'
        )
        self.declare_parameter(
            'control_topic',
            '/vehicle/control_cmd'
        )

        get_param = lambda name: self.get_parameter(name).value

        self.rate = float(get_param('control_rate'))
        self.k = float(get_param('stanley_gain'))
        self.ks = float(get_param('softening_constant'))

        self.steering_center = float(get_param('steering_center'))
        self.steering_scale = float(get_param('steering_scale'))
        self.max_steering = float(get_param('max_steering_angle_rad'))

        self.max_lane_age = float(get_param('max_lane_age'))
        self.max_status_age = float(get_param('max_status_age'))
        self.min_confidence = float(get_param('min_confidence'))

        self.enable_control = bool(get_param('enable_control'))

        self.lane = None
        self.speed = None

        self.lane_time = None
        self.status_time = None

        self.sequence = 0

        self.lane_sub = self.create_subscription(
            LaneDetection,
            get_param('lane_topic'),
            self.lane_callback,
            10
        )

        self.status_sub = self.create_subscription(
            VehicleStatus,
            get_param('status_topic'),
            self.status_callback,
            10
        )

        self.control_pub = self.create_publisher(
            VehicleControl,
            get_param('control_topic'),
            10
        )

        self.timer = self.create_timer(
            1.0 / self.rate,
            self.control_loop
        )

        self.get_logger().info(
            'Stanley Controller initialized | '
            f'Rate: {self.rate} Hz | '
            f'Control enabled: {self.enable_control}'
        )

    def lane_callback(self, msg):
        self.lane = msg
        self.lane_time = time.monotonic()

    def status_callback(self, msg):
        self.speed = max(0.0, float(msg.actual_speed_mps))
        self.status_time = time.monotonic()

    def publish_safe_command(self):
        msg = VehicleControl()

        self.sequence += 1
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.sequence = self.sequence

        msg.steering_position = self.steering_center
        msg.throttle_percent = 0.0
        msg.brake_percent = 0.0
        msg.enable = False

        self.control_pub.publish(msg)

    def control_loop(self):

        now = time.monotonic()

        # Check lane data availability
        if self.lane is None or self.lane_time is None:
            self.get_logger().warning(
                'Waiting for lane detection',
                throttle_duration_sec=2.0
            )
            self.publish_safe_command()
            return

        if now - self.lane_time > self.max_lane_age:
            self.get_logger().warning(
                'Lane detection timeout',
                throttle_duration_sec=2.0
            )
            self.publish_safe_command()
            return

        # Check lane validity
        if not self.lane.lane_detected:
            self.get_logger().warning(
                'Lane not detected',
                throttle_duration_sec=2.0
            )
            self.publish_safe_command()
            return

        if self.lane.confidence < self.min_confidence:
            self.get_logger().warning(
                'Lane confidence too low',
                throttle_duration_sec=2.0
            )
            self.publish_safe_command()
            return

        # Check vehicle speed feedback
        if self.speed is None or self.status_time is None:
            self.get_logger().warning(
                'Waiting for vehicle status',
                throttle_duration_sec=2.0
            )
            self.publish_safe_command()
            return

        if now - self.status_time > self.max_status_age:
            self.get_logger().warning(
                'Vehicle status timeout',
                throttle_duration_sec=2.0
            )
            self.publish_safe_command()
            return

        # Stanley inputs
        cte = float(self.lane.lateral_offset_m)
        heading_error = float(self.lane.heading_error_rad)
        velocity = self.speed

        # Stanley controller
        cross_track_term = math.atan2(
            self.k * cte,
            velocity + self.ks
        )

        steering_angle = heading_error + cross_track_term

        # Steering angle saturation
        steering_angle = max(
            -self.max_steering,
            min(self.max_steering, steering_angle)
        )

        # Convert steering angle into calibrated motor position.
        steering_position = (
            self.steering_center +
            self.steering_scale * steering_angle
        )

        # Vehicle steering position limits
        steering_position = max(
            0.0,
            min(70.0, steering_position)
        )

        msg = VehicleControl()

        self.sequence += 1
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.sequence = self.sequence

        msg.steering_position = float(steering_position)

        # Longitudinal control is not implemented yet.
        msg.throttle_percent = 0.0
        msg.brake_percent = 0.0

        # Enable only after explicit configuration and calibration.
        msg.enable = (
            self.enable_control and
            self.steering_scale > 0.0
        )

        self.control_pub.publish(msg)

        self.get_logger().info(
            f'CTE: {cte:+.3f} m | '
            f'HE: {heading_error:+.3f} rad | '
            f'Speed: {velocity:.2f} m/s | '
            f'Steering angle: {steering_angle:+.3f} rad | '
            f'Position: {steering_position:.2f} | '
            f'Enable: {msg.enable}',
            throttle_duration_sec=1.0
        )


def main(args=None):

    rclpy.init(args=args)

    node = StanleyController()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.publish_safe_command()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
