#!/usr/bin/env python3
"""
Headless CARLA CAV with ROS2 output.
This script spawns a CAV in CARLA and publishes its state to ROS2 topics
without requiring a display (no pygame).
"""

import carla
import time
import math
import threading

import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor

from sensor_msgs.msg import NavSatFix, Imu
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Quaternion
from scipy.spatial.transform import Rotation as R

import numpy as np


# Mcity GNSS origin
GNSS_ORIGIN = [42.3005934157, -83.699283188811]


class CarlaCAVNode(Node):
    """ROS2 node for publishing CAV state."""
    
    def __init__(self):
        super().__init__('carla_cav_node')
        
        # Publishers
        self.gnss_pub = self.create_publisher(NavSatFix, '/sensing/gnss/fix', 10)
        self.imu_pub = self.create_publisher(Imu, '/sensing/imu/imu_raw', 10)
        self.odom_pub = self.create_publisher(Odometry, '/sensing/odometry', 10)
        
        self.get_logger().info('CarlaCAVNode initialized')
    
    def publish_gnss(self, lat, lon, alt):
        msg = NavSatFix()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'gnss_link'
        msg.latitude = lat
        msg.longitude = lon
        msg.altitude = alt
        self.gnss_pub.publish(msg)
    
    def publish_imu(self, accel, gyro, orientation):
        msg = Imu()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'imu_link'
        
        msg.linear_acceleration.x = accel[0]
        msg.linear_acceleration.y = accel[1]
        msg.linear_acceleration.z = accel[2]
        
        msg.angular_velocity.x = gyro[0]
        msg.angular_velocity.y = gyro[1]
        msg.angular_velocity.z = gyro[2]
        
        msg.orientation.x = orientation[0]
        msg.orientation.y = orientation[1]
        msg.orientation.z = orientation[2]
        msg.orientation.w = orientation[3]
        
        self.imu_pub.publish(msg)
    
    def publish_odometry(self, position, orientation, linear_vel, angular_vel):
        msg = Odometry()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'odom'
        msg.child_frame_id = 'base_link'
        
        msg.pose.pose.position.x = position[0]
        msg.pose.pose.position.y = position[1]
        msg.pose.pose.position.z = position[2]
        
        msg.pose.pose.orientation.x = orientation[0]
        msg.pose.pose.orientation.y = orientation[1]
        msg.pose.pose.orientation.z = orientation[2]
        msg.pose.pose.orientation.w = orientation[3]
        
        msg.twist.twist.linear.x = linear_vel[0]
        msg.twist.twist.linear.y = linear_vel[1]
        msg.twist.twist.linear.z = linear_vel[2]
        
        msg.twist.twist.angular.x = angular_vel[0]
        msg.twist.twist.angular.y = angular_vel[1]
        msg.twist.twist.angular.z = angular_vel[2]
        
        self.odom_pub.publish(msg)


class HeadlessCAV:
    """Headless CAV controller for CARLA."""
    
    def __init__(self, host='127.0.0.1', port=2000):
        self.client = carla.Client(host, port)
        self.client.set_timeout(10.0)
        self.world = self.client.get_world()
        
        self.vehicle = None
        self.gnss_sensor = None
        self.imu_sensor = None
        
        # Spawn point (Mcity starting position)
        self.spawn_point = carla.Transform(
            carla.Location(x=-35.0, y=130.0, z=0.5),
            carla.Rotation(yaw=90.0)
        )
        
        # ROS2 setup
        rclpy.init()
        self.ros_node = CarlaCAVNode()
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.ros_node)
        
        # Start ROS2 spin thread
        self.ros_thread = threading.Thread(target=self._ros_spin, daemon=True)
        self.ros_thread.start()
        
        # Latest sensor data
        self.latest_gnss = None
        self.latest_imu = None
    
    def _ros_spin(self):
        """Spin ROS2 executor in background thread."""
        self.executor.spin()
    
    def spawn_vehicle(self):
        """Spawn the CAV vehicle."""
        blueprint_library = self.world.get_blueprint_library()
        vehicle_bp = blueprint_library.find('vehicle.lincoln.mkz_2020')
        vehicle_bp.set_attribute('role_name', 'CAV')
        vehicle_bp.set_attribute('color', '255, 0, 0')
        
        # Find valid spawn point
        spawn_points = self.world.get_map().get_spawn_points()
        if spawn_points:
            self.spawn_point = spawn_points[0]
        
        self.vehicle = self.world.spawn_actor(vehicle_bp, self.spawn_point)
        print(f"Spawned CAV at {self.spawn_point.location}")
        
        # Attach sensors
        self._attach_sensors()
        
        return self.vehicle
    
    def _attach_sensors(self):
        """Attach GNSS and IMU sensors to the vehicle."""
        blueprint_library = self.world.get_blueprint_library()
        
        # GNSS sensor
        gnss_bp = blueprint_library.find('sensor.other.gnss')
        gnss_bp.set_attribute('noise_alt_stddev', '0.0')
        gnss_bp.set_attribute('noise_lat_stddev', '0.0')
        gnss_bp.set_attribute('noise_lon_stddev', '0.0')
        gnss_transform = carla.Transform(carla.Location(x=0, y=0, z=2.0))
        self.gnss_sensor = self.world.spawn_actor(gnss_bp, gnss_transform, attach_to=self.vehicle)
        self.gnss_sensor.listen(self._gnss_callback)
        
        # IMU sensor
        imu_bp = blueprint_library.find('sensor.other.imu')
        imu_transform = carla.Transform(carla.Location(x=0, y=0, z=0))
        self.imu_sensor = self.world.spawn_actor(imu_bp, imu_transform, attach_to=self.vehicle)
        self.imu_sensor.listen(self._imu_callback)
        
        print("Attached GNSS and IMU sensors")
    
    def _gnss_callback(self, gnss_data):
        """Handle GNSS data."""
        self.latest_gnss = gnss_data
        self.ros_node.publish_gnss(
            gnss_data.latitude,
            gnss_data.longitude,
            gnss_data.altitude
        )
    
    def _imu_callback(self, imu_data):
        """Handle IMU data."""
        self.latest_imu = imu_data
        
        accel = [imu_data.accelerometer.x, imu_data.accelerometer.y, imu_data.accelerometer.z]
        gyro = [imu_data.gyroscope.x, imu_data.gyroscope.y, imu_data.gyroscope.z]
        
        # Convert compass to quaternion
        yaw = math.radians(imu_data.compass)
        r = R.from_euler('z', yaw)
        quat = r.as_quat()  # [x, y, z, w]
        
        self.ros_node.publish_imu(accel, gyro, quat)
    
    def publish_vehicle_state(self):
        """Publish current vehicle state."""
        if self.vehicle is None:
            return
        
        transform = self.vehicle.get_transform()
        velocity = self.vehicle.get_velocity()
        angular_velocity = self.vehicle.get_angular_velocity()
        
        # Position
        position = [transform.location.x, transform.location.y, transform.location.z]
        
        # Orientation as quaternion
        r = R.from_euler('zyx', [
            math.radians(transform.rotation.yaw),
            math.radians(transform.rotation.pitch),
            math.radians(transform.rotation.roll)
        ])
        orientation = r.as_quat()  # [x, y, z, w]
        
        # Velocities
        linear_vel = [velocity.x, velocity.y, velocity.z]
        angular_vel = [angular_velocity.x, angular_velocity.y, angular_velocity.z]
        
        self.ros_node.publish_odometry(position, orientation, linear_vel, angular_vel)
    
    def set_autopilot(self, enabled=True):
        """Enable/disable CARLA autopilot for testing."""
        if self.vehicle:
            self.vehicle.set_autopilot(enabled)
            print(f"Autopilot {'enabled' if enabled else 'disabled'}")
    
    def apply_control(self, throttle=0.0, steer=0.0, brake=0.0):
        """Apply control to the vehicle."""
        if self.vehicle:
            control = carla.VehicleControl(
                throttle=throttle,
                steer=steer,
                brake=brake
            )
            self.vehicle.apply_control(control)
    
    def run(self):
        """Main loop."""
        try:
            self.spawn_vehicle()
            
            # Enable autopilot for autonomous driving
            self.set_autopilot(True)
            
            print("CAV is running. Publishing to ROS2 topics...")
            print("Press Ctrl+C to stop.")
            
            while True:
                self.publish_vehicle_state()
                self.world.tick()
                time.sleep(0.05)  # 20 Hz
                
        except KeyboardInterrupt:
            print("\nShutting down...")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up actors and ROS2."""
        if self.gnss_sensor:
            self.gnss_sensor.destroy()
        if self.imu_sensor:
            self.imu_sensor.destroy()
        if self.vehicle:
            self.vehicle.destroy()
        
        self.executor.shutdown()
        rclpy.shutdown()
        print("Cleanup complete")


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Headless CARLA CAV with ROS2')
    parser.add_argument('--host', type=str, default='127.0.0.1', help='CARLA server host')
    parser.add_argument('--port', type=int, default=2000, help='CARLA server port')
    args = parser.parse_args()
    
    cav = HeadlessCAV(host=args.host, port=args.port)
    cav.run()


if __name__ == '__main__':
    main()
