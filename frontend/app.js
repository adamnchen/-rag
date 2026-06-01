const { createApp } = Vue;

createApp({
    data() {
        return {
            query: '',
            mode: 'auto',
            showAdvanced: false,
            loading: false,
            result: null,
            error: null,
            apiUrl: 'http://localhost:8000/api/query',
            apiKey: 'sk_hospital_rag_dev_123456',
            exampleQueries: [
                '怀孕都42周了还没生怎么办？',
                '我肚子疼了三天还拉肚子带血丝，可能是什么问题？',
                '孩子咳嗽发烧5天了一直不好，需要做什么检查？',
                '股骨颈骨折的临床路径是什么？',
                '慢性肾炎需要做哪些检查？'
            ],
            medicalExamples: [
                '主诉:腹部疼痛不适5天\n病史:腹部疼痛不适5天,大便次数增多,小便正常。无恶心,无呕吐。无发热。',
                '主诉:关节疼痛2周\n病史:双膝关节疼痛2周,活动后加重,休息后缓解。无红肿发热。',
                '主诉:咳嗽发热3天\n病史:咳嗽发热3天,体温最高38.5℃,伴有咽痛,无胸痛气促。'
            ],
            modeLabels: {
                auto: '智能识别',
                general_qa: '普通问答',
                medical_recommendation: '检查项目推荐',
                disease_query: '疾病路径查询',
                treatment_query: '治疗方案查询',
                symptom_consultation: '症状咨询',
                exam_recommendation: '检查推荐'
            }
        };
    },
    computed: {
        avgScore() {
            if (!this.result || !this.result.source_documents || this.result.source_documents.length === 0) {
                return 0;
            }
            const sum = this.result.source_documents.reduce((acc, doc) => acc + doc.similarity_score, 0);
            return ((sum / this.result.source_documents.length) * 100).toFixed(1);
        },
        uniqueFiles() {
            if (!this.result || !this.result.source_documents) {
                return 0;
            }
            const files = new Set(this.result.source_documents.map(doc => doc.file_name));
            return files.size;
        },
        currentExamples() {
            return this.mode === 'medical_recommendation' ? this.medicalExamples : this.exampleQueries;
        },
        modeLabel() {
            return this.modeLabels[this.mode] || this.mode;
        },
        inputPlaceholder() {
            if (this.mode === 'medical_recommendation') {
                return '请输入病历信息，例如：\n主诉:腹部疼痛不适5天\n病史:腹部疼痛不适5天,大便次数增多,小便正常。无恶心,无呕吐。无发热。';
            }
            return '请输入症状、疾病、检查需求或问题，例如：怀孕都42周了还没生怎么办？';
        },
        actionButtonText() {
            if (this.mode === 'medical_recommendation') {
                return '推荐检查项目';
            }
            return this.mode === 'auto' ? '智能查询' : '查询';
        }
    },
    methods: {
        async submitQuery() {
            if (!this.query.trim() || this.loading) {
                return;
            }

            this.loading = true;
            this.error = null;
            this.result = null;

            try {
                const response = await axios.post(
                    this.apiUrl,
                    {
                        question: this.query,
                        mode: this.mode
                    },
                    {
                        headers: {
                            'Content-Type': 'application/json',
                            'X-API-Key': this.apiKey
                        }
                    }
                );

                this.result = response.data;
            } catch (err) {
                this.error = err.response?.data?.detail || err.message || '查询失败，请检查后端服务是否正常运行';
                console.error('查询错误:', err);
            } finally {
                this.loading = false;
            }
        },
        switchMode(newMode) {
            this.mode = newMode;
            this.query = '';
            this.result = null;
            this.error = null;
        },
        intentLabel(intent) {
            return this.modeLabels[intent] || intent || '未知';
        }
    }
}).mount('#app');
