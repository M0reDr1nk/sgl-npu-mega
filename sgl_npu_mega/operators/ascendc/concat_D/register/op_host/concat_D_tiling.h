#ifndef CONCAT_TILING_H
#define CONCAT_TILING_H

#include <cstdint>

struct ConcatOpTilingData {
    uint32_t totalRows;    
    uint32_t x1Col;      
    uint32_t x2Col;       
    uint32_t yCol;        
    uint32_t blockRows;   
};

#endif // CONCAT_TILING_H
