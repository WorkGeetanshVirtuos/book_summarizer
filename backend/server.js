import { summarize_text } from "./controller/summarize_text.js";
import { summarize_pdf_target } from "./controller/summarize_pdf.js";
import express from 'express';
import multer from 'multer';
import cors from 'cors';
import { PDFExtract } from 'pdf.js-extract';

const pdfExtract = new PDFExtract();
const app = express();
const port = 3000;

app.use(express.json());
const upload = multer({ storage: multer.memoryStorage() });

app.use(cors({
    origin: 'http://localhost:5173'
}));


app.get('/', (req, res) => {
  res.send('Hello World! Welcome to the book Summarizer backend.')
})

/***** Summarize Text **********/
app.post('/summarize_text', (req, res) => {
    let text = req.body.text;
    summarize_text(text).then((result)=>{
        res.send({summary: result});
    }).catch((error)=>{
        res.status(500).send({error: error.message});   
    });
});

/***** Summarize PDF : gist/one page/abridged/progressive summary **********/
app.post('/summarize_pdf', upload.single('pdf'), async (req, res) => {
    try {
        if (!req.file) {
            return res.status(400).send({ error: "No PDF file uploaded." });
        }

        const pdf_buffer = req.file.buffer;
        let summary_type = req.query.summary_type

        const options = {
            lastPage: 20
        }; 

        pdfExtract.extractBuffer(pdf_buffer, options, async(err, data) => {
            let entire_book = '';

            for(let i=0; i<data.pages.length; i++){
                    if(data.pages.length >= 7 && i<5) continue; 
                    let page = data.pages[i];
                    entire_book += page.content.map(item => item.str).join(' ');
            }
            
            if(summary_type == "g"){
                summarize_pdf_target(entire_book, 200, res); //Return gist
            }
            else if(summary_type == "o"){
                summarize_pdf_target(entire_book, 500, res);  //Return one page target
            }
            else{
                res.status(400).send({ error: "Invalid summary type requested" });
            }
        })            
        

    } catch (error) {
        res.status(500).send({ error: error.message });
    }
});


app.listen(port, () => {
    console.log(`Example app listening on port ${port}`)
})
