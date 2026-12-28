#include "wrapper.h"

void uart_wrapper_feed(uart_index_enum uart_n, char cmd[]){
    char buffer[259];
    uint8_t length;
    if(strlen(cmd) >= 255){
        length = 255;
    }
    else{
        length = (uint8_t)strlen(cmd);
    }
    uint8_t i;
    uint16_t checksum = HEADER + length;
    for(i = 0; i < length; i++){
        checksum += (uint8_t)cmd[i];
    }
    uint8_t check = (uint8_t)(checksum & 0xFF);
    buffer[0] = HEADER;
    buffer[1] = length;
    for(i = 0; i < length; i++){
        buffer[i+2] = cmd[i];
    }
    buffer[i+2] = check;
    buffer[i+3] = FOOTER;
    uart_write_buffer(uart_n, (uint8*)buffer, i+4);
}

int uart_printf(uart_index_enum uart_n, const char *format, ...){
    va_list args;
    char buffer[1024];
    int needed;

    va_start(args, format);
    needed = vsnprintf(buffer, sizeof(buffer), format, args);
    va_end(args);

    if(needed < 0){
        return -1;
    }
    if(needed < sizeof(buffer)){
        uart_wrapper_feed(uart_n, buffer);
    }else{
        return -1;
    }
    return needed;
}
