from setuptools import setup

package_name = 'a_perception'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='aBAJA Software Team',
    maintainer_email='team@example.com',
    description='aBAJA perception: LKA-OD lane detection',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'lane_detection_node = a_perception.lane_detection_node:main',
        ],
    },
)
