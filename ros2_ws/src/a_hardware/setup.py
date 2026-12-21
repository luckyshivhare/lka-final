from setuptools import setup

package_name = 'a_hardware'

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
    description='aBAJA hardware drivers and IPG CarMaker bridge',
    license='Apache-2.0',
    entry_points={
       'console_scripts': [
     'carmaker_bridge_node = a_hardware.carmaker_bridge_node:main',
     'camera_node = a_hardware.camera_node:main',
     ],
    },
)
