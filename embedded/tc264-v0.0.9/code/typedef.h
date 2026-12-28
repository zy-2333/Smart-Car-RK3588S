#ifndef _TYPEDEF_H_
#define _TYPEDEF_H_

#include "zf_common_headfile.h"

// case_manager

typedef enum{
    CASE_STATE_RUNNING,
    CASE_STATE_WAITING,
    CASE_STATE_PARKING
} case_state_t;

typedef struct{
    case_state_t now_state;
    uint32_t refresh_timer;
} case_manager_t;

// case_manager

// pid

typedef struct{
    float32 kp;
    float32 ki;
    float32 kd;
    float32 integral_threshold;
    float32 output_threshold;
} pid_setting_t;

typedef struct{
    pid_setting_t setting;
    float32 target;
    float32 output;
    float32 prev_data;
    float64 integral;
} pid_control_t;

// pid

// ring_buffer

typedef struct{
    uint8_t *buffer;
    uint32_t size;
    uint32_t head;
    uint32_t tail;
} ring_buffer_t;

// ring_buffer

// parser

typedef enum{
    UART_PARSER_STATE_WAIT_HEADER,
    UART_PARSER_STATE_WAIT_LENGTH,
    UART_PARSER_STATE_WAIT_DATA,
    UART_PARSER_STATE_WAIT_CHECKSUM,
    UART_PARSER_STATE_WAIT_FOOTER
} uart_parser_state_t;

typedef struct{
    uart_parser_state_t state;
    uint8_t length;
    uint8_t data_count;
    uint32_t timer;
    uint8_t checksum;
    char data_buffer[255];
} uart_parser_t;

// parser

// sensor

typedef struct{
    float32 x;
    float32 y;
    float32 yaw;
} self_localization_t;

// sensor

#endif
