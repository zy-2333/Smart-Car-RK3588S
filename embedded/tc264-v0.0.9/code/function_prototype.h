#ifndef _FUNCTION_PROTOTYPE_H_
#define _FUNCTION_PROTOTYPE_H_

#include "zf_common_headfile.h"

// helper

float64 randn(void);

// helper

// case_manager

void case_init(case_manager_t *case_manager);

void case_manage(case_manager_t *case_manager);

// case_manager

// sensor

void encoder_init(void);

void encoder_get(void);

float32 v_trans(int16_t data);

float32 yaw_trans(int16_t data);

void yaw_integral(void);

void self_location(void);

// sensor

// motor

void motor_init(void);

void motor_control(float32 left_duty, float32 right_duty);

// motor

// pid

void pid_init(pid_control_t *pid, float32 kp, float32 ki, float32 kd, float32 integral_threshold, float32 output_threshold);

void pid_set_k(pid_control_t *pid, float32 kp, float32 ki, float32 kd);

float32 pid_control(pid_control_t *pid, float32 new_data);

void motor_pid(float32 target_v);

// pid

// ring_buffer

void ring_buffer_init(ring_buffer_t *rb, uint8_t *buffer, uint32_t size);

bool ring_buffer_is_empty(ring_buffer_t *rb); // @suppress("Type cannot be resolved")

bool ring_buffer_write(ring_buffer_t *rb, uint8_t data); // @suppress("Type cannot be resolved")

bool ring_buffer_read(ring_buffer_t *rb, uint8_t *data); // @suppress("Type cannot be resolved")

bool ring_buffer_write_from_uart(uart_index_enum uart_n, ring_buffer_t *rb); // @suppress("Type cannot be resolved")

// ring_buffer

// sevo_motor

void servo_motor_init(void);

void servo_motor_control(int16_t angle);

// void servo_motor_pid(int16_t angle); // undo

// sevo_motor

// test

void test_uart_init(void);

void test_pid(pid_control_t *pid);

void test_pid_simulate(pid_control_t *pid);

void test_servo_motor(void);

void test_motor(void);

// test

// wrapper

void uart_wrapper_feed(uart_index_enum uart_n, char cmd[]);

int uart_printf(uart_index_enum uart_n, const char *format, ...);

// wrapper

// parser

void com_uart_init(void);

void uart_parser_init(uart_parser_t *parser);

void uart_parser_feed(uart_parser_t *parser, uint8_t byte);

void uart_parser_check(uart_parser_t *parser);

void uart_parser_feed_from_rb(ring_buffer_t *rb, uart_parser_t *parser);

uint8_t cmd_parser(char input[]);

// parser

#endif
