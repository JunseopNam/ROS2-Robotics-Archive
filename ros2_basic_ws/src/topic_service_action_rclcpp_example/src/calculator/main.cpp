#include <cstdio>
#include <memory>

#include "rclcpp/rclcpp.hpp"
#include "rcutils/cmdline_parser.h"
#include "calculator/calculator.hpp"

void print_help()
{
  printf("Usage: calculator [-h]\n");
  printf("  -h : Show this help message.\n");
}

int main(int argc, char * argv[])
{
  if (rcutils_cli_option_exist(argv, argv + argc, "-h")) {
    print_help();
    return 0;
  }

  rclcpp::init(argc, argv);
  auto node = std::make_shared<Calculator>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
