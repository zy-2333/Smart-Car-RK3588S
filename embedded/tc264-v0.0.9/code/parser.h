#ifndef _PARSER_H_
#define _PARSER_H_

#include "zf_common_headfile.h"

#define COM_UART_INDEX    (UART_2) // UART2
#define COM_UART_BAUDRATE (921600)
#define COM_UART_TX_PIN   (UART2_TX_P10_5) // UART2_TX_P10_5 UART0_TX_P14_0
#define COM_UART_RX_PIN   (UART2_RX_P10_6) // UART2_RX_P10_6 UART0_RX_P14_1

#define UART_PARSER_TIMER_MAX (2500)

extern float32 target_v;
extern int16_t target_yaw;
extern pid_control_t pid_lv;
extern pid_control_t pid_rv;
// extern pid_control_t pid_yaw;

extern case_manager_t case_manager;

#endif
