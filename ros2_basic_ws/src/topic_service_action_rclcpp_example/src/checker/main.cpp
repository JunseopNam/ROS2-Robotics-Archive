#include <cstdio>
#include <memory>
#include <string>

#include "rclcpp/rclcpp.hpp"
#include "rcutils/cmdline_parser.h"
#include "checker/checker.hpp"

void print_help()
{
  printf("For checker node:\n");
  printf("node_name [-h] [-g goal_total_sum]\n");
  printf("Options:\n");
  printf("\t-h Help           : Print this help function.\n");
  printf("\t-g goal_total_sum : Set goal total sum (default: 50.0).\n");
}

int main(int argc, char * argv[])
{
  if (rcutils_cli_option_exist(argv, argv + argc, "-h")) {
    print_help();
    return 0;
  }

  rclcpp::init(argc, argv);

  float goal_total_sum = 50.0;
  char * cli_options = rcutils_cli_get_option(argv, argv + argc, "-g");
  if (nullptr != cli_options) {
    goal_total_sum = std::stof(cli_options);
  }

  auto checker = std::make_shared<Checker>(goal_total_sum);

  rclcpp::spin(checker);
  rclcpp::shutdown();

  return 0;
}
