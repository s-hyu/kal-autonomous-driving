from glob import glob
from setuptools import find_packages, setup

package_name = "map_recorder"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="zheng wang",
    maintainer_email="usnkm@student.kit.edu",
    description="CSV recorders for lane-map path and perception outputs.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "path_csv_recorder = map_recorder.path_csv_recorder:main",
            "perception_csv_recorder = map_recorder.perception_csv_recorder:main",
            "odom_csv_recorder = map_recorder.odom_csv_recorder:main",
        ],
    },
)
