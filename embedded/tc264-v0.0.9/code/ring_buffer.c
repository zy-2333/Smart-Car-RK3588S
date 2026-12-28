#include "zf_common_headfile.h"

void ring_buffer_init(ring_buffer_t *rb, uint8_t *buffer, uint32_t size){
    rb->buffer = buffer;
    rb->size = size;
    rb->head = 0;
    rb->tail =0;
}

bool ring_buffer_is_empty(ring_buffer_t *rb){
    return rb->head == rb->tail;
}

bool ring_buffer_write(ring_buffer_t *rb, uint8_t data){
    uint32_t next_head = (rb->head + 1) & (rb->size - 1);
    if(next_head == rb->tail){
        return false;
    }
    rb->buffer[rb->head] = data;
    rb->head = next_head;
    return true;
}

bool ring_buffer_read(ring_buffer_t *rb, uint8_t *data){
    if(rb->head == rb->tail){
        return false;
    }
    *data = rb->buffer[rb->tail];
    rb->tail = (rb->tail + 1) & (rb->size - 1);
    return true;
}

bool ring_buffer_write_from_uart(uart_index_enum uart_n, ring_buffer_t *rb){
    uint32_t next_head = (rb->head + 1) & (rb->size - 1);
    if(next_head == rb->tail){
        return false;
    }
    uint8_t data;
    uart_query_byte(uart_n, &data);
    rb->buffer[rb->head] = data;
    rb->head = next_head;
    return true;
}
