from setuptools import find_packages, setup

package_name = 'controller_pkg'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/models', ['models/clue_cnn.pt']),
        ('share/' + package_name + '/config', ['controller_pkg/competition_config.yaml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='fizzer',
    maintainer_email='shaiv.ramdhani@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
           'my_controller = controller_pkg.navigation_node:main',
           'road_follower = controller_pkg.navigation_node:main',
           'capture_frames = controller_pkg.capture_frames:main',
           'pedestrian_test = controller_pkg.pedestrian_test:main',
           'imititation_driver = controller_pkg.imitation_driver:main',
        ],
    },
)
