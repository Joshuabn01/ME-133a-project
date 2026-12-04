from setuptools import find_packages, setup

package_name = 'me133a_project'

otherfiles = [
    ('share/' + package_name + '/launch',
     ['launch/canadarm.launch.py', 'launch/canadarm_view.launch.py']),
    ('share/' + package_name + '/urdf', ['urdf/canadarm2.urdf']),
    ('share/' + package_name + '/rviz',   ['rod_visualization.rviz']),
]


setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ]+otherfiles,
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='robot',
    maintainer_email='robot@todo.todo',
    description='ME 133a project',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'rod_motion = me133a_project.rod_motion:main',
            'trajectory = me133a_project.trajectory:main',
        ],
    },
)
