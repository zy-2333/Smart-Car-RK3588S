#ifndef _VARIABLE_H_
#define _VARIABLE_H_

#include "zf_common_headfile.h"

#pragma section all "cpu0_dsram"

#define RB_SIZE (4096)

uint8_t uart_parser_rb_buffer[RB_SIZE];
ring_buffer_t uart_parser_rb;

uart_parser_t uart_parser;

float32 target_v = 0;
int16_t target_yaw = 0;

pid_control_t pid_lv;
pid_control_t pid_rv;
// pid_control_t pid_yaw;

// sensor

int16_t encoder_left_res = 0;
int16_t encoder_right_res = 0;

extern int16 imu660ra_gyro_x, imu660ra_gyro_y, imu660ra_gyro_z;
extern int16 imu660ra_acc_x, imu660ra_acc_y, imu660ra_acc_z;

self_localization_t localization = {0};

case_manager_t case_manager;

// sensor

#pragma section all restore

#endif
