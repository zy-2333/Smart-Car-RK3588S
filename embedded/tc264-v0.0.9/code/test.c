#include "test.h"

// Seekfree_TC264_Opensource_Library\libraries\zf_components\printf_redirect.c

int fputc(int ch, FILE *stream)
{
    uart_write_byte(TEST_UART_INDEX, (char)ch);
    return (ch);
}

void test_uart_init(void){
    uart_init(TEST_UART_INDEX, TEST_UART_BAUDRATE, TEST_UART_TX_PIN, TEST_UART_RX_PIN);
    printf("Run In TestMode\r\n");
}

void test_pid(pid_control_t *pid){
    static uint32_t count = 0;
    if(count == 0 || count == 2500){
        pid->target = 100;
    }
    if(count == 500){
        pid->target = 200;
    }
    if(count == 1000){
        pid->target = 0;
    }
    if(count == 1500){
        pid->target = -100;
    }
    if(count == 2000){
        pid->target = -200;
    }
    if(count == 2500){
        count = 0;
    }
    count++;
}

void test_pid_simulate(pid_control_t *pid){
    static uint32_t count = 0;
    if(count == 0 || count == 2500){
        pid->target = 100;
    }
    if(count == 500){
        pid->target = 200;
    }
    if(count == 1000){
        pid->target = 0;
    }
    if(count == 1500){
        pid->target = -100;
    }
    if(count == 2000){
        pid->target = -200;
    }
    if(count == 2500){
        count = 0;
    }
    pid_control(pid, pid->output * (1 + 0.001 * randn()) + 0.01 * randn());
    pid->output = pid->output * (1 + 0.01 * randn()) + 0.1 * randn();
    count++;
}

void test_servo_motor(void){
    static bool done = 0;
    if(done){
        return;
    }
    static int16_t duty = SERVO_MOTOR_RIGHT;
    static uint8_t count = 0;
    if(count < 5){
        duty++;
        if(duty > SERVO_MOTOR_LEFT){
            duty = SERVO_MOTOR_RIGHT;
            count++;
        }
        servo_motor_control(SERVO_MOTOR_MID - duty);
    }
    else{
        done = 1;
        gpio_init(P20_9, GPO, GPIO_LOW, GPO_PUSH_PULL);
        servo_motor_control(0);
    }
}

void test_motor(void){
    static bool done = 0;
    if(done){
        return;
    }
    static int16_t duty = 0;
    static uint8_t count = 0;
    if(count < 5){
        duty++;
        if(duty > 1000){
            duty = -1000;
            count++;
        }
        motor_control(duty, duty);
    }
    else{
        done = 1;
        gpio_init(P20_9, GPO, GPIO_LOW, GPO_PUSH_PULL);
        motor_control(0, 0);
    }
}
