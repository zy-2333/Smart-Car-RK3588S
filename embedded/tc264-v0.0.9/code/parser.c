#include "parser.h"

void com_uart_init(void){
    uart_init(COM_UART_INDEX, COM_UART_BAUDRATE, COM_UART_TX_PIN, COM_UART_RX_PIN);
    uart_rx_interrupt(COM_UART_INDEX, 1);
    uart_printf(COM_UART_INDEX, "COM Connect\r\n");
}

void uart_parser_init(uart_parser_t *parser){
    parser->state = UART_PARSER_STATE_WAIT_HEADER;
    parser->length = 0;
    parser->data_count = 0;
    parser->timer = 0;
    parser->checksum = 0;
}

void uart_parser_feed(uart_parser_t *parser, uint8_t byte){
    switch(parser->state){
        case UART_PARSER_STATE_WAIT_HEADER:
            parser->timer = 0;
            memset(parser->data_buffer, '\0', 255);
            if(byte == 0xAA){
                parser->state = UART_PARSER_STATE_WAIT_LENGTH;
                parser->checksum = byte;
            }
            break;

        case UART_PARSER_STATE_WAIT_LENGTH:
            parser->length = byte;
            parser->checksum += byte;
            if(parser->length == 0){
                parser->state = UART_PARSER_STATE_WAIT_CHECKSUM;
            } else{
                parser->state = UART_PARSER_STATE_WAIT_DATA;
                parser->data_count = 0;
            }
            break;

        case UART_PARSER_STATE_WAIT_DATA:
            if(parser->data_count < parser->length){
                parser->data_buffer[parser->data_count] = (char)byte;
                parser->checksum += byte;
                parser->data_count++;
            }
            if(parser->data_count >= parser->length){
                parser->state = UART_PARSER_STATE_WAIT_CHECKSUM;
            }
            break;

        case UART_PARSER_STATE_WAIT_CHECKSUM:
            if((parser->checksum & 0xFF) == byte){
                parser->state = UART_PARSER_STATE_WAIT_FOOTER;
            } else{
                parser->state = UART_PARSER_STATE_WAIT_HEADER;
            }
            break;

        case UART_PARSER_STATE_WAIT_FOOTER:
            if(byte == 0x55){
                uart_printf(COM_UART_INDEX, "Success.Time:%d\r\n",parser->timer);
                uart_printf(COM_UART_INDEX, "Run %d cmd.\r\n", cmd_parser(parser->data_buffer));
            }
            parser->state = UART_PARSER_STATE_WAIT_HEADER;
            break;

        default:
            parser->state = UART_PARSER_STATE_WAIT_HEADER;
            break;
    }
}

void uart_parser_check(uart_parser_t *parser){
    if(parser->state != UART_PARSER_STATE_WAIT_HEADER){
        parser->timer++;
    }
    if(parser->timer >= UART_PARSER_TIMER_MAX){
        parser->state = UART_PARSER_STATE_WAIT_HEADER;
        uart_printf(COM_UART_INDEX, "Timeout.Time:%d\r\n",parser->timer);
        parser->timer = 0;
    }
}

void uart_parser_feed_from_rb(ring_buffer_t *rb, uart_parser_t *parser){
    uint8_t data;
    while(!ring_buffer_is_empty(rb)){
        if(ring_buffer_read(rb, &data)){
            uart_parser_feed(parser, data);
        }
    }
}

uint8_t cmd_parser(char input[]){
    char *head = NULL;
    uint8_t count = 0;
    char buffer[255];

    head = strstr(input, "-v.set");
    if(head != NULL){
        strncpy(buffer, head, strlen(head));
        buffer[strlen(head)] = '\0';
        float32 float32_buffer_0;
        if(sscanf(buffer, "-v.set %f", &float32_buffer_0) == 1){
            target_v = float32_buffer_0;
            pid_lv.target = float32_buffer_0;
            pid_rv.target = float32_buffer_0;
            //case_manager.now_state = CASE_STATE_RUNNING;
            //case_manager.refresh_timer = 20000;
            uart_printf(COM_UART_INDEX, "v.set:%.2f\r\n", float32_buffer_0);
            count++;
        }
    }

    head = strstr(input, "-yaw.set");
    if(head != NULL){
        strncpy(buffer, head, strlen(head));
        buffer[strlen(head)] = '\0';
        int16_t int16_buffer_0;
        if(sscanf(buffer, "-yaw.set %d", &int16_buffer_0) == 1){
            if(int16_buffer_0 > SERVO_MOTOR_LEFT - SERVO_MOTOR_MID){
                int16_buffer_0 = SERVO_MOTOR_LEFT - SERVO_MOTOR_MID;
            }
            else if(int16_buffer_0 < SERVO_MOTOR_RIGHT - SERVO_MOTOR_MID){
                int16_buffer_0 = SERVO_MOTOR_RIGHT - SERVO_MOTOR_MID;
            }
            target_yaw = int16_buffer_0;
            // pid_yaw.target = int16_buffer_0;
            //case_manager.now_state = CASE_STATE_RUNNING;
            //case_manager.refresh_timer = 20000;
            uart_printf(COM_UART_INDEX, "yaw.set:%d\r\n", int16_buffer_0);
            count++;
        }
    }

    head = strstr(input, "-lv.pid.set");
    if(head != NULL){
        strncpy(buffer, head, strlen(head));
        buffer[strlen(head)] = '\0';
        float32 float32_buffer_0, float32_buffer_1, float32_buffer_2;
        if(sscanf(buffer, "-lv.pid.set %f %f %f", &float32_buffer_0, &float32_buffer_1, &float32_buffer_2) == 3){
            pid_set_k(&pid_lv, float32_buffer_0, float32_buffer_1, float32_buffer_2);
            uart_printf(COM_UART_INDEX, "lv.pid.set:%.2f %.2f %.2f\r\n", float32_buffer_0, float32_buffer_1, float32_buffer_2);
            count++;
        }
    }

    head = strstr(input, "-rv.pid.set");
    if(head != NULL){
        strncpy(buffer, head, strlen(head));
        buffer[strlen(head)] = '\0';
        float32 float32_buffer_0, float32_buffer_1, float32_buffer_2;
        if(sscanf(buffer, "-rv.pid.set %f %f %f", &float32_buffer_0, &float32_buffer_1, &float32_buffer_2) == 3){
            pid_set_k(&pid_rv, float32_buffer_0, float32_buffer_1, float32_buffer_2);
            uart_printf(COM_UART_INDEX, "rv.pid.set:%.2f %.2f %.2f\r\n", float32_buffer_0, float32_buffer_1, float32_buffer_2);
            count++;
        }
    }

//    head = strstr(input, "-yaw.pid.set");
//    if(head != NULL){
//        strncpy(buffer, head, strlen(head));
//        buffer[strlen(head)] = '\0';
//        float32 float32_buffer_0, float32_buffer_1, float32_buffer_2;
//        if(sscanf(buffer, "-yaw.pid.set %f %f %f", &float32_buffer_0, &float32_buffer_1, &float32_buffer_2) == 3){
//            pid_set_k(&pid_yaw, float32_buffer_0, float32_buffer_1, float32_buffer_2);
//            uart_printf(COM_UART_INDEX, "yaw.pid.set:%.2f %.2f %.2f\r\n", float32_buffer_0, float32_buffer_1, float32_buffer_2);
//            count++;
//        }
//    }

    head = strstr(input, "-stop");
    if(head != NULL){
        //case_manager.now_state = CASE_STATE_RUNNING;
        //case_manager.refresh_timer = 0;
        target_v = 0;
        target_yaw = 0;
        servo_motor_control(0);
        motor_control(0, 0);
        uart_printf(COM_UART_INDEX, "Stop\r\n");
        count++;
    }

    head = strstr(input, "-return");
    if(head != NULL){
        //case_manager.now_state = CASE_STATE_RUNNING;
        //case_manager.refresh_timer = 20000;
        uart_printf(COM_UART_INDEX, "Return\r\n");
        count++;
    }

    return count;

}

