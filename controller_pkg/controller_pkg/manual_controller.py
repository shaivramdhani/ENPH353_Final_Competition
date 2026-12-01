#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist

import pygame


class ManualController(Node):

    def __init__(self):
        super().__init__('manual_controller')

        self.cmd_pub = self.create_publisher(
            Twist, '/cmd_vel', 10
        )

        # Driving settings
        self.linear_speed = 0.5
        self.angular_speed = 1.2
        self.control_rate = 10

        # Initialize Pygame
        pygame.init()

        self.screen = pygame.display.set_mode((500, 250))

        pygame.display.set_caption(
            "ENPH353 Manual Controller"
        )

        self.font = pygame.font.Font(None, 28)
        self.clock = pygame.time.Clock()


    def publish_velocity(self, linear, angular):

        msg = Twist()

        msg.linear.x = float(linear)
        msg.angular.z = float(angular)

        self.cmd_pub.publish(msg)


    def run(self):

        running = True

        while running and rclpy.ok():

            for event in pygame.event.get():

                if event.type == pygame.QUIT:
                    running = False

            keys = pygame.key.get_pressed()

            linear = 0.0
            angular = 0.0

            # Forward and reverse
            if keys[pygame.K_w]:
                linear += self.linear_speed

            if keys[pygame.K_s]:
                linear -= self.linear_speed

            # Left and right
            if keys[pygame.K_a]:
                angular += self.angular_speed

            if keys[pygame.K_d]:
                angular -= self.angular_speed

            # Precision driving mode
            if keys[pygame.K_LSHIFT]:
                linear *= 0.5
                angular *= 0.5

            # Stop if space is pressed or focus is lost
            if (
                keys[pygame.K_SPACE]
                or not pygame.key.get_focused()
                or not running
            ):
                linear = 0.0
                angular = 0.0

            # Publish command to ROS
            self.publish_velocity(linear, angular)

            # Update display
            self.screen.fill((25, 25, 25))

            lines = [
                "ENPH353 Manual Controller",
                "WASD: Drive",
                "SHIFT: Precision mode",
                "SPACE: Stop",
                f"Linear velocity: {linear:.2f} m/s",
                f"Angular velocity: {angular:.2f} rad/s"
            ]

            for i, line in enumerate(lines):

                text = self.font.render(
                    line, True, (255, 255, 255)
                )

                self.screen.blit(text, (20, 20 + i * 35))

            pygame.display.flip()

            rclpy.spin_once(self, timeout_sec=0)

            # Maintain control frequency
            self.clock.tick(self.control_rate)


def main(args=None):

    rclpy.init(args=args)

    node = ManualController()

    try:
        node.run()

    except KeyboardInterrupt:
        pass

    finally:

        if rclpy.ok():
            node.publish_velocity(0.0, 0.0)

        pygame.quit()
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()