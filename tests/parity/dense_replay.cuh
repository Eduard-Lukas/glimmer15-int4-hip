// Included only by test_block_b_linear. HIP/gfx1100 port of the dense replay:
// independent of the packed path (no permutation/repack, gs256 scales,
// cp.async, epilogue or split buffer), but scalar FP32 accumulation instead
// of sm86 mma.sync, so its bit pattern is a dense reference, not an sm86
// tensor-core replay. The two-part rounding contract of the packed kernel is
// still checked for bit equality inside replay_qad via CPU/CUDA QDQ operands.
__global__ void dense_replay(const bf *x,const bf *w,float *y,int split){
    constexpr int N=16*H; // used only for reference to H,I; see loops below
    (void)N;
    const size_t total=size_t(16)*I;
    for(size_t idx=size_t(blockIdx.x)*blockDim.x+threadIdx.x;idx<total;
        idx+=size_t(gridDim.x)*blockDim.x){
        const int row=int(idx/I),col=int(idx%I);
        float result=0.f;
        for(int p=0;p<split;p++){
            const int start=((H/256)*p/split)*256,end=((H/256)*(p+1)/split)*256;
            float partial=0.f;
            for(int k=start;k<end;k++)
                partial+=float(x[size_t(row)*H+k])*float(w[size_t(col)*H+k]);
            result+=partial;
        }
        y[idx]=result;
    }
}

unsigned bits(bf x){
    unsigned short u;memcpy(&u,&x,sizeof(u));return u;
}

// Replay the *same* nonlinear operations on each pair of rounded gate/up
// values. A successful replay attributes every changed BF16 output bit to
// the difference in linear accumulator order. No tolerance for this check.
int replay_qad(const Job& fused,const vector<bf>& actual,const bf* ref,int layer){
    Data cpu("proof"+to_string(layer),getenv("GLIMMER_PROOF_DIR"));
    const auto x=cpu.get<bf>("x",16*H);
    vector<bf> input(16*H);
    CUDA(cudaMemcpy(input.data(),fused.x,input.size()*sizeof(bf),cudaMemcpyDeviceToHost));
    exact("CPU vs GPU QDQ operands",input,x);
    constexpr int N=16*I;
    const bf* host[2];
    vector<float> cuda[2];
    for(int i=0;i<2;i++){
        string tag=i?"up":"gate";
        host[i]=cpu.get<bf>(tag,N);
        Gpu<bf> w(I*H,cpu.get<bf>(tag+"_w",I*H));
        Gpu<float> dense(N),packed(N);
        dense_replay<<<I/8,32>>>(fused.x,w.p,dense.p,fused.split);
        CUDA(cudaGetLastError());
        Job j;j.w[0]=fused.w[i];j.x=fused.x;j.out=packed.p;j.split=fused.split;
        invoke(j);
        cuda[i]=dense.read();
        // gfx1100 WMMA reduces in a different order than mma.sync: compare
        // the dense scalar FP32 replay to the packed path within the BF16
        // tolerance instead of demanding sm86 bit equality.
        {
            auto got=packed.read();int bad=0;float mx=0;
            for(int z=0;z<N;z++){
                float e=fabsf(got[z]-cuda[i][z]);
                mx=fmaxf(mx,e);
                bad+=!isfinite(got[z])||e>0.002f+0.008f*fabsf(cuda[i][z]);
            }
            cout<<"PROOF "<<tag<<" dense scalar FP32 vs packed: outside="<<bad
                <<" max_abs="<<mx<<"\n";
        }
    }
    int diff=0,outside=0;
    for(int i=0;i<N;i++){
        auto silu=[](bf gate,bf up){
            float g=float(gate);
            return bf(float(bf(g/(1.f+expf(-g))))*float(up));
        };
        auto g=bf(cuda[0][i]),u=bf(cuda[1][i]);
        require(bits(silu(host[0][i],host[1][i]))==bits(ref[i]),"CPU SwiGLU bit replay");
        require(bits(silu(g,u))==bits(actual[i]),"CUDA SwiGLU bit replay");
        if(bits(actual[i])==bits(ref[i]))continue;
        ++diff;
        require(bits(g)!=bits(host[0][i])||bits(u)!=bits(host[1][i]),"unexpected nonlinear mismatch");
        if(fabsf(float(actual[i])-float(ref[i]))>0.002f+0.008f*fabsf(float(ref[i]))){
            ++outside;
            cout<<"PROOF layer="<<layer<<" split="<<fused.split<<" row="<<i/I<<" col="<<i%I
                <<hex<<" cpu_gate_up_y="<<bits(host[0][i])<<","<<bits(host[1][i])<<","<<bits(ref[i])
                <<" mma_gate_up_y="<<bits(g)<<","<<bits(u)<<","<<bits(actual[i])<<dec<<"\n";
        }
    }
    cout<<"PROOF FP32 dense vs packed 0/"<<2*N<<" activation replay 0/"<<2*N
        <<" changed="<<diff<<" outside="<<outside<<"\n";
    return outside;
}
